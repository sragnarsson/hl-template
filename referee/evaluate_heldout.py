"""Blind held-out referee script.

Agents must NOT read or run this during search. Run only on frozen artifacts:
    uv run python referee/evaluate_heldout.py freeze/<name>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from hl.harness import evaluate_samples, load_verified_policy, verify_frozen_manifest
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
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON summary output")
    args = parser.parse_args(argv)

    manifest = verify_frozen_manifest(args.freeze_dir)
    policy_path = args.freeze_dir / "policy.py"
    allowed = getattr(_HeldoutAdapter, "ALLOWED_IMPORTS", ())
    policy_mod = load_verified_policy("hl_frozen_policy", policy_path, extra_allowed_imports=allowed)

    samples = load_heldout_samples()
    outcomes = evaluate_samples(policy_mod, _HeldoutAdapter, samples)
    mean_score = sum(o.score for o in outcomes) / max(1, len(outcomes))
    pass_count = sum(o.passed for o in outcomes)
    pass_rate = pass_count / max(1, len(outcomes))
    p_bytes = manifest["policy_metrics"]["bytes"]

    print(f"Referee verified SHA-256 for '{manifest['name']}' ({p_bytes} B)")
    print(f"  Held-out score:     {mean_score:.4f}")
    print(f"  Held-out pass rate: {pass_rate:.1%} ({pass_count}/{len(outcomes)})")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": manifest["name"],
            "policy_bytes": p_bytes,
            "heldout_score": round(mean_score, 6),
            "heldout_pass_rate": round(pass_rate, 6),
            "passed": pass_count,
            "total": len(outcomes),
        }
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
