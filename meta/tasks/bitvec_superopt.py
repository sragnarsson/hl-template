"""Branchless 4-lane 8-bit clamped SAD + sign-mask packer meta-task (Lean/EoP style).

Target specification for `a_i, b_i in 0..255` and `clamp in 1..1020`:
    sad   = sum(abs(a_i - b_i) for i in range(4))
    mask  = sum((1 << i) for i in range(4) if a_i < b_i)
    out   = (min(clamp, sad) << 4) | mask

Uses `TrackedInt` to verify exactness, enforce branch-free execution (no `if`, loops,
comparisons, `abs`, `min`, or `max`), and minimize primitive bitwise/arithmetic ops.
"""

from __future__ import annotations

import random
import time
from pathlib import Path
from types import ModuleType
from typing import Any

from hl.formal import (
    BranchDisallowedError,
    TrackedInt,
    check_equivalence_and_ops,
    wrap_tracked_ints,
)
from hl.protocol import Sample

MAX_OPS = 48


def reference_fn(inp: dict[str, Any]) -> int:
    sad = 0
    mask = 0
    for i in range(4):
        ai = int(inp[f"a{i}"])
        bi = int(inp[f"b{i}"])
        sad += abs(ai - bi)
        if ai < bi:
            mask |= 1 << i
    clamped = min(int(inp["clamp"]), sad)
    return (clamped << 4) | mask


def _corner_inputs() -> list[dict[str, int]]:
    vals = [0, 1, 127, 128, 254, 255]
    clamps = [1, 15, 255, 256, 511, 512, 1019, 1020]
    rng = random.Random(77)
    inputs: list[dict[str, int]] = [
        {"a0": 0, "a1": 0, "a2": 0, "a3": 0, "b0": 0, "b1": 0, "b2": 0, "b3": 0, "clamp": 1020},
        {"a0": 0, "a1": 0, "a2": 0, "a3": 0, "b0": 255, "b1": 255, "b2": 255, "b3": 255, "clamp": 1020},
        {"a0": 255, "a1": 255, "a2": 255, "a3": 255, "b0": 0, "b1": 0, "b2": 0, "b3": 0, "clamp": 1},
        {"a0": 127, "a1": 128, "a2": 254, "a3": 1, "b0": 128, "b1": 127, "b2": 255, "b3": 0, "clamp": 512},
    ]
    while len(inputs) < 256:
        inputs.append(
            {
                "a0": rng.choice(vals),
                "a1": rng.choice(vals),
                "a2": rng.choice(vals),
                "a3": rng.choice(vals),
                "b0": rng.choice(vals),
                "b1": rng.choice(vals),
                "b2": rng.choice(vals),
                "b3": rng.choice(vals),
                "clamp": rng.choice(clamps),
            }
        )
    return inputs


def load_dev_samples() -> list[Sample]:
    rng = random.Random(42)
    samples: list[Sample] = []
    for i in range(40):
        obs = {
            f"a{k}": rng.randint(0, 255) for k in range(4)
        } | {
            f"b{k}": rng.randint(0, 255) for k in range(4)
        } | {"clamp": rng.choice([1, 64, 255, 512, 768, 1020])}
        samples.append(
            Sample(
                sample_id=f"bv-{i:03d}",
                obs=obs,
                target=reference_fn(obs),
                metadata={"split": "train" if i < 24 else "val"},
            )
        )
    return samples


def load_golden_samples(_golden_path: Path) -> list[Sample]:
    cases = [
        {"a0": 0, "a1": 0, "a2": 0, "a3": 0, "b0": 0, "b1": 0, "b2": 0, "b3": 0, "clamp": 1020},
        {"a0": 10, "a1": 200, "a2": 5, "a3": 100, "b0": 20, "b1": 100, "b2": 5, "b3": 250, "clamp": 200},
    ]
    return [Sample(sample_id=f"gold-bv-{i}", obs=c, target=reference_fn(c)) for i, c in enumerate(cases)]


def run_sample(
    policy_module: ModuleType, sample: Sample
) -> tuple[dict[str, Any], dict[str, Any], float]:
    counter = [0]
    wrapped = wrap_tracked_ints(sample.obs, counter, ban_comparisons=True)
    t0 = time.perf_counter()
    try:
        res = policy_module.decide(wrapped, {})
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        raw_val = res[0] if isinstance(res, tuple) and len(res) == 2 else res
        val = int(raw_val) if isinstance(raw_val, TrackedInt) else raw_val
        pred = {"val": val, "ops": counter[0], "branch_err": None}
    except BranchDisallowedError as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        pred = {"val": None, "ops": counter[0], "branch_err": str(exc)}
    diag = {
        "ops": pred["ops"],
        "hex": hex(pred["val"]) if isinstance(pred["val"], int) else str(pred["branch_err"]),
        "target_hex": hex(int(sample.target)),
    }
    return pred, diag, round(elapsed_ms, 5)


def score_sample(sample: Sample, prediction: dict[str, Any]) -> tuple[bool, float, str | None]:
    if prediction.get("branch_err"):
        return False, 0.0, "branch_forbidden"
    if prediction["val"] == sample.target:
        ops = int(prediction["ops"])
        return True, round(max(1.0, 100.0 - 0.8 * ops), 4), None
    return False, 0.0, "mismatch"


def summarize_obs(obs: dict[str, Any], prediction: dict[str, Any]) -> dict[str, Any]:
    return {
        "clamp": obs["clamp"],
        "d0": obs["a0"] - obs["b0"],
        "d1": obs["a1"] - obs["b1"],
        "ops": prediction["ops"],
    }


def check_invariants(policy_module: ModuleType) -> list[Any]:
    """Verify exact equivalence across corner lattice + branch-free EoP op budget."""
    return check_equivalence_and_ops(
        policy_module,
        reference_fn,
        _corner_inputs(),
        max_ops=MAX_OPS,
        ban_branches=True,
    )
