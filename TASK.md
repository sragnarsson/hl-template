# TASK.md — Heuristic Learning Task Contract

> Fill in every section below before starting an HL search. Treat this file as the **frozen specification** for the coding agent.

## 1. Objective & Primary Metric
- **Goal:** Replace/beat the baseline with a compact, deterministic code policy in [`policy/current.py`](policy/current.py).
- **Primary metric:** `score` (higher is better; replace with your domain's exact metric, e.g., top-1 accuracy, episode return, win rate, FLIP perceptual score, F1).
- **Target threshold / baseline to beat:** `>= 0.90` on dev split (update for your domain).

## 2. Runtime Policy Interface (Frozen)
The policy lives in `policy/current.py` and exposes:
```python
def decide(obs: dict, state: dict | None = None) -> tuple[object, dict]:
    """Map one public observation (plus optional policy-owned state) to (action/prediction, diagnostics)."""
```
- The policy **may** keep its own internal state/memory across steps if stateful.
- The policy **may** load a small, inspectable artifact file (e.g., lookup tables, fitted closed-form weights, decision trees) declared in `freeze/<name>/manifest.json`.

## 3. Hard Constraints (Non-Negotiable)
1. **No neural networks or gradient descent** at runtime (and during task fitting, unless explicitly relaxed here).
2. **Zero LLM tokens at runtime:** The coding agent runs *offline* during HL search; `policy/current.py` must execute deterministically without calling any LLM API.
3. **No leakage / no peeking:**
   - **NEVER** read, import, inspect, or modify anything inside `referee/` during search.
   - Only consume public observations supplied by `task/adapter.py`.
   - Do not inspect hidden simulator internals, test labels, or external reference solutions.
4. **Resource caps:**
   - Max p95 per-sample latency: `5.0 ms` (adjust per domain).
   - Max policy footprint: prefer minimal bytes & AST complexity; compress after every new best score.

## 4. Evaluation Protocol & Stopping Rules
- **Dev evaluation:** `uv run hl eval --kind <explore|tune|pivot|compress> --hypothesis "..."`
- **Golden regressions:** Every case in `task/golden.json` must pass before promoting a new best.
- **Anti-tuning cap:** After **2 consecutive `tune` rounds** inside the same structure, pause, state the shared assumption in `PLAN.md`, and run a falsifying probe or structural `pivot`.
- **Submission:** Freeze the chosen candidate with `uv run hl freeze <name>` before any human/CI runs `referee/evaluate_heldout.py`.
