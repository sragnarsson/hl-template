"""Append-only HL ledger, contrastive diffing, and 2-round anti-tuning guardrail."""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hl.protocol import SampleOutcome, TrialRecord

SUMMARY_COLUMNS = [
    "trial_id",
    "timestamp_utc",
    "kind",
    "structure_tag",
    "dev_score",
    "pass_rate",
    "golden_passed",
    "golden_total",
    "p95_latency_ms",
    "policy_bytes",
    "policy_loc",
    "policy_ast_nodes",
    "is_new_best",
    "status",
    "hypothesis",
]


@dataclass(frozen=True)
class DiffSummary:
    """Sample-level comparison between two HL trials."""

    trial_a: str
    trial_b: str
    fixed: list[tuple[SampleOutcome, SampleOutcome]]
    regressed: list[tuple[SampleOutcome, SampleOutcome]]
    persistent_failures: list[tuple[SampleOutcome, SampleOutcome]]
    stable_passes: int
    failure_tag_counts_b: dict[str, int]


@dataclass(frozen=True)
class GuardrailStatus:
    """Status of Weng's 2-round anti-tuning rule within the active structure."""

    should_pause: bool
    consecutive_tunes: int
    active_structure: str | None
    message: str


def trials_path(ledger_dir: Path) -> Path:
    return ledger_dir / "trials.jsonl"


def summary_csv_path(ledger_dir: Path) -> Path:
    return ledger_dir / "summary.csv"


def trace_path(ledger_dir: Path, trial_id: str) -> Path:
    return ledger_dir / "traces" / f"{trial_id}.jsonl"


def load_trials(ledger_dir: Path) -> list[TrialRecord]:
    path = trials_path(ledger_dir)
    if not path.exists():
        return []
    records: list[TrialRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        records.append(TrialRecord.from_dict(json.loads(line)))
    return records


def next_trial_id(existing: list[TrialRecord]) -> str:
    return f"T{len(existing) + 1:04d}"


def best_valid_trial(trials: list[TrialRecord]) -> TrialRecord | None:
    valid = [t for t in trials if t.status != "rejected_golden"]
    if not valid:
        return None
    # Higher score wins; ties favor smaller byte footprint (compression preference).
    return max(valid, key=lambda t: (round(t.dev_score, 9), -t.policy.bytes))


def append_trial(ledger_dir: Path, record: TrialRecord, outcomes: list[SampleOutcome]) -> None:
    ledger_dir.mkdir(parents=True, exist_ok=True)
    t_path = trials_path(ledger_dir)
    with t_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record.to_dict(), sort_keys=True) + "\n")

    traces_dir = ledger_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    with trace_path(ledger_dir, record.trial_id).open("w", encoding="utf-8") as fh:
        for outcome in outcomes:
            fh.write(json.dumps(outcome.to_dict(), sort_keys=True) + "\n")

    _rewrite_summary_csv(ledger_dir, load_trials(ledger_dir))


def _rewrite_summary_csv(ledger_dir: Path, trials: list[TrialRecord]) -> None:
    c_path = summary_csv_path(ledger_dir)
    with c_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for t in trials:
            writer.writerow(
                {
                    "trial_id": t.trial_id,
                    "timestamp_utc": t.timestamp_utc,
                    "kind": t.kind,
                    "structure_tag": t.structure_tag,
                    "dev_score": f"{t.dev_score:.6f}",
                    "pass_rate": f"{t.pass_rate:.6f}",
                    "golden_passed": t.golden_passed,
                    "golden_total": t.golden_total,
                    "p95_latency_ms": f"{t.p95_latency_ms:.4f}",
                    "policy_bytes": t.policy.bytes,
                    "policy_loc": t.policy.loc,
                    "policy_ast_nodes": t.policy.ast_nodes,
                    "is_new_best": t.is_new_best,
                    "status": t.status,
                    "hypothesis": t.hypothesis,
                }
            )


def load_trace(ledger_dir: Path, trial_id: str) -> list[SampleOutcome]:
    path = trace_path(ledger_dir, trial_id)
    if not path.exists():
        raise FileNotFoundError(f"Trace file not found for {trial_id}: {path}")
    outcomes: list[SampleOutcome] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        outcomes.append(SampleOutcome.from_dict(json.loads(line)))
    return outcomes


def diff_trials(
    ledger_dir: Path,
    trial_a: str,
    trial_b: str,
) -> DiffSummary:
    outcomes_a = {o.sample_id: o for o in load_trace(ledger_dir, trial_a)}
    outcomes_b = {o.sample_id: o for o in load_trace(ledger_dir, trial_b)}
    common_ids = sorted(set(outcomes_a) & set(outcomes_b))

    fixed: list[tuple[SampleOutcome, SampleOutcome]] = []
    regressed: list[tuple[SampleOutcome, SampleOutcome]] = []
    persistent: list[tuple[SampleOutcome, SampleOutcome]] = []
    stable_passes = 0
    tag_counts: Counter[str] = Counter()

    for sid in common_ids:
        a = outcomes_a[sid]
        b = outcomes_b[sid]
        if not b.passed:
            tag_counts[b.failure_tag or "unclassified"] += 1
        if not a.passed and b.passed:
            fixed.append((a, b))
        elif a.passed and not b.passed:
            regressed.append((a, b))
        elif not a.passed and not b.passed:
            persistent.append((a, b))
        else:
            stable_passes += 1

    return DiffSummary(
        trial_a=trial_a,
        trial_b=trial_b,
        fixed=fixed,
        regressed=regressed,
        persistent_failures=persistent,
        stable_passes=stable_passes,
        failure_tag_counts_b=dict(tag_counts.most_common()),
    )


def check_anti_tuning_guardrail(
    trials: list[TrialRecord],
    max_consecutive_tunes: int = 2,
) -> GuardrailStatus:
    """Enforce the 2-round tuning pause from Weng's explore-policy protocol."""
    if not trials:
        return GuardrailStatus(
            should_pause=False,
            consecutive_tunes=0,
            active_structure=None,
            message="No trials recorded yet. Start with `--kind explore`.",
        )

    active_structure = trials[-1].structure_tag
    consecutive = 0
    for record in reversed(trials):
        if record.structure_tag != active_structure:
            break
        if record.kind == "tune":
            consecutive += 1
        elif record.kind == "compress":
            # Compression passes do not reset or increment structural tuning count.
            continue
        else:
            break

    if consecutive >= max_consecutive_tunes:
        return GuardrailStatus(
            should_pause=True,
            consecutive_tunes=consecutive,
            active_structure=active_structure,
            message=(
                f"PAUSE: {consecutive} consecutive tuning rounds inside structure "
                f"'{active_structure}'. List the shared assumption in PLAN.md and run "
                "a falsifying probe or structural `--kind pivot` before tuning further."
            ),
        )

    return GuardrailStatus(
        should_pause=False,
        consecutive_tunes=consecutive,
        active_structure=active_structure,
        message=(
            f"OK ({consecutive}/{max_consecutive_tunes} consecutive tuning rounds in "
            f"structure '{active_structure}')."
        ),
    )


def find_contrastive_pairs(
    outcomes: list[SampleOutcome],
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Pair failing samples with their closest passing neighbor using numeric obs_summary."""
    failures = [o for o in outcomes if not o.passed]
    passes = [o for o in outcomes if o.passed]
    pairs: list[dict[str, Any]] = []

    def numeric_vec(obs: dict[str, Any]) -> dict[str, float]:
        return {k: float(v) for k, v in obs.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}

    pass_vecs = [(p, numeric_vec(p.obs_summary)) for p in passes]

    for fail in failures[:limit]:
        f_vec = numeric_vec(fail.obs_summary)
        nearest: SampleOutcome | None = None
        best_dist = float("inf")
        if f_vec and pass_vecs:
            for cand, c_vec in pass_vecs:
                shared = set(f_vec) & set(c_vec)
                if not shared:
                    continue
                dist = sum((f_vec[k] - c_vec[k]) ** 2 for k in shared) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    nearest = cand
        pairs.append(
            {
                "failure": fail,
                "nearest_pass": nearest,
                "distance": round(best_dist, 4) if nearest is not None else None,
            }
        )
    return pairs
