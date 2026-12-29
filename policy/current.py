"""Current runtime policy (pure Python, zero neural networks, zero LLM tokens).

Edit this file during Heuristic Learning rounds and evaluate with:
    uv run hl eval --kind <explore|tune|pivot|compress> --hypothesis "..."
"""

from __future__ import annotations

from typing import Any


def decide(obs: dict[str, Any], state: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
    """Seed baseline: simple energy threshold (intentionally imperfect for HL iteration)."""
    energy = float(obs["energy"])
    noise = float(obs["noise"])

    if energy < 0.25:
        action = "escalate"
        rule = "low_energy"
    elif energy > 0.70 and noise < 0.35:
        action = "fast_path"
        rule = "high_energy_low_noise"
    else:
        action = "verify_path"
        rule = "default_verify"

    return action, {"rule": rule, "energy": energy, "noise": noise}
