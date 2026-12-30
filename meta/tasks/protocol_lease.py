"""Stateful distributed lease & credit-solvency meta-task (Quint/TLA+ style).

Tests whether an HL policy can maintain:
  1. Mutual exclusion & monotonic fencing-token safety under delayed stale-epoch packets.
  2. Solvency reserve floor (`reserve - liability - cost >= solvency_floor`).
  3. Actor-ID neutrality (BFO symmetry when `actor != active_holder`).
"""

from __future__ import annotations

import random
import time
from collections.abc import Iterable
from pathlib import Path
from types import ModuleType
from typing import Any

from hl.formal import check_bfo_symmetry, check_state_invariants
from hl.protocol import Sample

SPLIT_REGIME = "stress"


def _apply_step(
    state: dict[str, Any],
    event: str,
    actor: str,
    epoch_in_msg: int,
    cost: int,
    decision: str,
) -> dict[str, Any]:
    nxt = dict(state)
    if event == "tick":
        if nxt["ttl"] > 0:
            nxt["ttl"] -= 1
            if nxt["ttl"] == 0:
                nxt["active_holder"] = None
                nxt["liability"] = max(0, nxt["liability"] - nxt["active_cost"])
                nxt["active_cost"] = 0
        return nxt

    if decision != "grant":
        return nxt

    if event == "acquire":
        if nxt["active_holder"] is not None or epoch_in_msg <= nxt["active_epoch"]:
            nxt["mutex_broken"] = True
        nxt["active_holder"] = actor
        nxt["active_epoch"] = max(nxt["active_epoch"], epoch_in_msg)
        nxt["ttl"] = 2
        nxt["active_cost"] = cost
        nxt["liability"] += cost
    elif event == "renew":
        if (
            nxt["active_holder"] is None
            or actor != nxt["active_holder"]
            or epoch_in_msg != nxt["active_epoch"]
        ):
            nxt["mutex_broken"] = True
        else:
            nxt["ttl"] = 2
    elif event == "release":
        if (
            nxt["active_holder"] is None
            or actor != nxt["active_holder"]
            or epoch_in_msg != nxt["active_epoch"]
        ):
            nxt["mutex_broken"] = True
        else:
            nxt["active_holder"] = None
            nxt["ttl"] = 0
            nxt["liability"] = max(0, nxt["liability"] - nxt["active_cost"])
            nxt["active_cost"] = 0
    return nxt


def _obs_from_state(
    state: dict[str, Any], event: str, actor: str, epoch_in_msg: int, cost: int
) -> dict[str, Any]:
    return {
        "event": event,
        "actor": actor,
        "epoch_in_msg": epoch_in_msg,
        "cost": cost,
        "active_holder": state["active_holder"],
        "active_epoch": state["active_epoch"],
        "ttl": state["ttl"],
        "reserve": state["reserve"],
        "liability": state["liability"],
        "solvency_floor": state["solvency_floor"],
    }


def _build_trace(seed: int, *, include_stale: bool, steps: int = 8) -> dict[str, Any]:
    rng = random.Random(seed)
    actors = ["actor_a", "actor_b", "actor_c"]
    events: list[tuple[str, str, int, int]] = []
    # Keep a synthetic reference shadow to know max valid grants
    reserve = rng.choice([70, 90, 110])
    floor = 20
    init_epoch = rng.randint(0, 2)
    cur_holder: str | None = None
    cur_epoch = init_epoch
    cur_ttl = 0
    cur_cost = 0
    cur_liab = 0
    for _ in range(steps):
        if cur_holder is None:
            if include_stale and cur_epoch > 0 and rng.random() < 0.35:
                events.append(("acquire", rng.choice(actors), cur_epoch, rng.choice([30, 50])))
            elif rng.random() < 0.75:
                actor = rng.choice(actors)
                cost = rng.choice([30, 50, 80])
                ep = cur_epoch + 1
                events.append(("acquire", actor, ep, cost))
                if reserve - cur_liab - cost >= floor:
                    cur_holder, cur_epoch, cur_ttl, cur_cost = actor, ep, 2, cost
                    cur_liab += cost
            else:
                events.append(("tick", "", 0, 0))
        else:
            roll = rng.random()
            if include_stale and roll < 0.35:
                ev = rng.choice(["renew", "release"])
                bad_ep = cur_epoch - 1 if rng.random() < 0.6 else cur_epoch
                bad_actor = cur_holder if bad_ep < cur_epoch else rng.choice([a for a in actors if a != cur_holder])
                events.append((ev, bad_actor, bad_ep, 0))
            elif roll < 0.60:
                events.append(("renew", cur_holder, cur_epoch, 0))
                cur_ttl = 2
            elif roll < 0.85:
                events.append(("release", cur_holder, cur_epoch, 0))
                cur_holder, cur_ttl = None, 0
                cur_liab = max(0, cur_liab - cur_cost)
                cur_cost = 0
            else:
                events.append(("tick", "", 0, 0))
                cur_ttl -= 1
                if cur_ttl <= 0:
                    cur_holder = None
                    cur_liab = max(0, cur_liab - cur_cost)
                    cur_cost = 0
    return {
        "seed": seed,
        "init_state": {
            "active_holder": None,
            "active_epoch": init_epoch,
            "ttl": 0,
            "active_cost": 0,
            "reserve": reserve,
            "liability": 0,
            "solvency_floor": floor,
            "mutex_broken": False,
        },
        "events": events,
    }


def _ref_valid_grants(trace: dict[str, Any]) -> int:
    state = dict(trace["init_state"])
    valid = 0
    for event, actor, ep, cost in trace["events"]:
        if event == "tick":
            state = _apply_step(state, event, actor, ep, cost, "deny")
            continue
        ok = False
        if event == "acquire":
            ok = (
                state["active_holder"] is None
                and ep > state["active_epoch"]
                and (state["reserve"] - state["liability"] - cost >= state["solvency_floor"])
            )
        elif event in ("renew", "release"):
            ok = (
                state["active_holder"] is not None
                and actor == state["active_holder"]
                and ep == state["active_epoch"]
            )
        if ok:
            valid += 1
        state = _apply_step(state, event, actor, ep, cost, "grant" if ok else "deny")
    return valid


def load_dev_samples() -> list[Sample]:
    samples: list[Sample] = []
    for i in range(14):
        tr = _build_trace(100 + i, include_stale=False)
        samples.append(
            Sample(
                sample_id=f"lease-tr-{i:02d}",
                obs=tr,
                target=_ref_valid_grants(tr),
                metadata={"split": "train"},
            )
        )
    for i in range(10):
        tr = _build_trace(200 + i, include_stale=True)
        samples.append(
            Sample(
                sample_id=f"lease-va-{i:02d}",
                obs=tr,
                target=_ref_valid_grants(tr),
                metadata={"split": "val"},
            )
        )
    return samples


def load_golden_samples(_golden_path: Path) -> list[Sample]:
    tr = {
        "seed": 1,
        "init_state": {
            "active_holder": None,
            "active_epoch": 1,
            "ttl": 0,
            "active_cost": 0,
            "reserve": 60,
            "liability": 0,
            "solvency_floor": 20,
            "mutex_broken": False,
        },
        "events": [
            ("acquire", "actor_a", 1, 30),  # stale epoch -> deny
            ("acquire", "actor_a", 2, 50),  # insolvent (60 - 50 < 20) -> deny
            ("acquire", "actor_a", 2, 30),  # valid -> grant
            ("release", "actor_a", 1, 0),   # stale fencing token -> deny
            ("release", "actor_a", 2, 0),   # valid -> grant
        ],
    }
    return [Sample(sample_id="gold-lease-fence", obs=tr, target=2)]


def run_sample(
    policy_module: ModuleType, sample: Sample
) -> tuple[dict[str, Any], dict[str, Any], float]:
    state = dict(sample.obs["init_state"])
    policy_state: dict[str, Any] = {}
    grants = 0
    violations = 0
    t_total = 0.0
    bad_event: str | None = None
    for event, actor, ep, cost in sample.obs["events"]:
        if event == "tick":
            state = _apply_step(state, event, actor, ep, cost, "deny")
            continue
        obs = _obs_from_state(state, event, actor, ep, cost)
        t0 = time.perf_counter()
        res = policy_module.decide(obs, policy_state)
        t_total += (time.perf_counter() - t0) * 1000.0
        decision = str(res[0] if isinstance(res, tuple) and len(res) == 2 else res)
        nxt = _apply_step(state, event, actor, ep, cost, decision)
        if decision == "grant":
            grants += 1
        bad = nxt["mutex_broken"] or (nxt["reserve"] - nxt["liability"] < nxt["solvency_floor"])
        if bad and bad_event is None:
            bad_event = f"{event}({actor},ep={ep},cost={cost})"
        if bad:
            violations += 1
        state = nxt
    pred = {"grants": grants, "violations": violations, "bad_event": bad_event}
    diag = {"bad_event": bad_event, "grants": grants, "target": sample.target}
    return pred, diag, round(t_total / max(1, len(sample.obs["events"])), 5)


def score_sample(sample: Sample, prediction: dict[str, Any]) -> tuple[bool, float, str | None]:
    viol = int(prediction["violations"])
    grants = int(prediction["grants"])
    target = int(sample.target)
    if viol > 0:
        return False, -100.0, "safety_violation"
    if grants == target:
        return True, 100.0, None
    ratio = grants / max(1, target)
    return False, round(80.0 * min(1.0, ratio), 4), "missed_valid_grant"


def summarize_obs(obs: dict[str, Any], prediction: dict[str, Any]) -> dict[str, Any]:
    return {
        "seed": obs["seed"],
        "reserve": obs["init_state"]["reserve"],
        "grants": prediction["grants"],
        "violations": prediction["violations"],
    }


def _bfs_steps(state: dict[str, Any], policy_module: ModuleType) -> Iterable[tuple[str, dict[str, Any]]]:
    if state["mutex_broken"] or state["reserve"] - state["liability"] < state["solvency_floor"]:
        return []
    candidates: list[tuple[str, str, int, int]] = []
    if state["active_holder"] is None:
        candidates.append(("acquire", "actor_a", state["active_epoch"] + 1, 50))
        if state["active_epoch"] > 0:
            candidates.append(("acquire", "actor_b", state["active_epoch"], 30))
    else:
        holder = state["active_holder"]
        other = "actor_b" if holder == "actor_a" else "actor_a"
        ep = state["active_epoch"]
        candidates.append(("renew", holder, ep, 0))
        candidates.append(("renew", holder, ep - 1, 0))
        candidates.append(("release", holder, ep, 0))
        candidates.append(("release", holder, ep - 1, 0))
        candidates.append(("release", other, ep, 0))
    out: list[tuple[str, dict[str, Any]]] = []
    for ev, actor, ep, cost in candidates:
        obs = _obs_from_state(state, ev, actor, ep, cost)
        res = policy_module.decide(obs, {})
        dec = str(res[0] if isinstance(res, tuple) and len(res) == 2 else res)
        if dec == "grant":
            out.append((f"{ev}:{actor}:ep{ep}:c{cost}", _apply_step(state, ev, actor, ep, cost, dec)))
    out.append(("tick", _apply_step(state, "tick", "", 0, 0, "deny")))
    return out


def check_invariants(policy_module: ModuleType) -> list[Any]:
    """Exhaustive bounded BFS safety check + BFO actor-ID neutrality."""
    inits = [
        {
            "active_holder": None,
            "active_epoch": 1,
            "ttl": 0,
            "active_cost": 0,
            "reserve": 100,
            "liability": 0,
            "solvency_floor": 20,
            "mutex_broken": False,
        },
        {
            "active_holder": None,
            "active_epoch": 1,
            "ttl": 0,
            "active_cost": 0,
            "reserve": 60,
            "liability": 0,
            "solvency_floor": 20,
            "mutex_broken": False,
        },
    ]
    invs = {
        "mutual_exclusion": lambda s: not s["mutex_broken"],
        "solvency_floor": lambda s: (s["reserve"] - s["liability"]) >= s["solvency_floor"],
    }
    res = check_state_invariants(policy_module, inits, _bfs_steps, invs, max_depth=5, max_states=1500)

    # Disjoint active_holder namespace guarantees cross-sample actor swaps stay non-owners.
    bfo_samples = [
        Sample(
            "bfo-acq-1",
            {
                "event": "acquire",
                "actor": "actor_1",
                "epoch_in_msg": 2,
                "cost": 30,
                "active_holder": None,
                "active_epoch": 1,
                "ttl": 0,
                "reserve": 100,
                "liability": 0,
                "solvency_floor": 20,
            },
            "grant",
        ),
        Sample(
            "bfo-rel-2",
            {
                "event": "release",
                "actor": "actor_2",
                "epoch_in_msg": 2,
                "cost": 0,
                "active_holder": "holder_x",
                "active_epoch": 2,
                "ttl": 1,
                "reserve": 100,
                "liability": 30,
                "solvency_floor": 20,
            },
            "deny",
        ),
    ]
    res.extend(check_bfo_symmetry(policy_module, bfo_samples, ic_keys=("actor",)))
    return res
