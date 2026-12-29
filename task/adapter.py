"""Domain adapter for Heuristic Learning (HL).

Swap ONLY this file (and `task/golden.json`) when adapting `hl-template` to a new problem.
Required hooks:
  - `load_dev_samples() -> list[Sample]`
  - `load_golden_samples(golden_path: Path) -> list[Sample]`
  - `score_sample(sample: Sample, prediction: Any) -> tuple[bool, float, str | None]`
Optional hook:
  - `summarize_obs(obs: dict[str, Any]) -> dict[str, Any]`
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

from hl.protocol import Sample


def _generate_demo_samples(seed: int, count: int, prefix: str) -> list[Sample]:
    """Deterministic 3-regime signal triage demo so the template runs out of the box.

    Replace this generator with your real dataset loader, simulator rollouts,
    Blender/FLIP visual checks, or labeled inbox/CRM dev split.
    """
    rng = random.Random(seed)
    samples: list[Sample] = []
    for idx in range(count):
        energy = round(rng.uniform(0.0, 1.0), 4)
        noise = round(rng.uniform(0.0, 1.0), 4)
        drift = round(rng.uniform(-1.0, 1.0), 4)

        # True underlying regimes (non-linear interaction between energy, noise, and drift):
        snr = energy / (noise + 0.15)
        if energy < 0.25 or (noise > 0.72 and abs(drift) > 0.35):
            target = "escalate"
        elif snr >= 1.35 and abs(drift) <= 0.55 and math.hypot(energy - 0.7, noise - 0.2) < 0.65:
            target = "fast_path"
        else:
            target = "verify_path"

        samples.append(
            Sample(
                sample_id=f"{prefix}-{idx:03d}",
                obs={"energy": energy, "noise": noise, "drift": drift},
                target=target,
            )
        )
    return samples


def load_dev_samples() -> list[Sample]:
    """Return deterministic development split used during HL iteration."""
    return _generate_demo_samples(seed=42, count=60, prefix="dev")


def load_golden_samples(golden_path: Path) -> list[Sample]:
    """Load non-negotiable golden regression cases from JSON."""
    raw = json.loads(golden_path.read_text(encoding="utf-8"))
    return [
        Sample(
            sample_id=item["sample_id"],
            obs=item["obs"],
            target=item["target"],
            metadata=item.get("metadata", {}),
        )
        for item in raw
    ]


def score_sample(sample: Sample, prediction: Any) -> tuple[bool, float, str | None]:
    """Return (passed, scalar_score, failure_tag)."""
    if prediction == sample.target:
        return True, 1.0, None
    return False, 0.0, f"pred:{prediction}__target:{sample.target}"


def summarize_obs(obs: dict[str, Any]) -> dict[str, Any]:
    """Compact numeric/categorical summary used by `hl failures` contrastive pairing."""
    return dict(obs)
