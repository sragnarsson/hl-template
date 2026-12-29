"""Blind held-out referee script.

Agents must NOT read or run this during search. Run only on frozen artifacts:
    uv run python referee/evaluate_heldout.py freeze/<name>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from hl.harness import evaluate_samples, load_module_from_path, verify_frozen_manifest
from task.adapter import _generate_demo_samples, score_sample, summarize_obs


class _HeldoutAdapter:
    """Minimal adapter exposing scoring hooks for the sealed held-out split."""

    score_sample = staticmethod(score_sample)
    summarize_obs = staticmethod(summarize_obs)


def load_heldout_samples():
    """Disjoint held-out evaluation split (seed 9001, never seen during dev search)."""
    return _generate_demo_samples(seed=9001, count=120, prefix="heldout")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Blind held-out referee for frozen HL policies")
    parser.add_argument("freeze_dir", type=Path, help="Path to frozen artifact dir (e.g. freeze/v1)")
    args = parser.parse_args(argv)

    manifest = verify_frozen_manifest(args.freeze_dir)
    policy_path = args.freeze_dir / "policy.py"
    policy_mod = load_module_from_path("hl_frozen_policy", policy_path)

    samples = load_heldout_samples()
    outcomes = evaluate_samples(policy_mod, _HeldoutAdapter, samples)
    mean_score = sum(o.score for o in outcomes) / max(1, len(outcomes))
    pass_rate = sum(1 for o in outcomes if o.passed) / max(1, len(outcomes))
    p_bytes = manifest["policy_metrics"]["bytes"]

    print(f"Referee verified SHA-256 for '{manifest['name']}' ({p_bytes} B)")
    print(f"  Held-out score:     {mean_score:.4f}")
    print(f"  Held-out pass rate: {pass_rate:.1%} ({sum(o.passed for o in outcomes)}/{len(outcomes)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
