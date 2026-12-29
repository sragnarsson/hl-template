# AGENTS.md — Heuristic Learning (HL) Operating Manual

This repository uses **Heuristic Learning (HL)**: an offline coding agent iteratively synthesizes, tests, and compresses pure-code policies in `@policy/current.py` without neural networks, gradient descent, or runtime LLM calls.

## Entry Points
- `@TASK.md` — frozen task contract (metric, runtime interface, hard constraints, caps).
- `@PLAN.md` — active hypotheses, shared structural assumptions, and compression log (never delete history).
- `@policy/current.py` — the runtime policy artifact (`decide(obs, state=None) -> (pred, diag)`).
- `@task/adapter.py` & `@task/golden.json` — deterministic dev split (optionally tagged `metadata={"split": "train"|"val"}` for overfit detection) + golden regressions.
- `@.agents/skills/explore-policy/SKILL.md` — mandatory failure-driven iteration & trigger→probe protocol.
- `@ledger/trials.jsonl`, `@ledger/failed_directions.md`, `@ledger/meta_rules.md` — persistent HL memory.
- `@meta/evaluate_template.py` — Meta-HL self-evaluation suite for evolving `hl-template` itself.

## Commands (Always Use `uv`)
```bash
uv sync                                                           # Install dev dependencies
uv run pytest                                                     # Framework unit & integration tests
uv run ruff check .                                               # Lint check
uv run python meta/evaluate_template.py                           # Meta-HL harness self-audit (6 probes)
uv run hl eval --kind explore --hypothesis "Baseline"             # Run dev eval + inner split + golden checks
uv run hl status                                                  # Best trial, overfit gaps, 2-round guardrail
uv run hl failures                                                # Compact contrastive failure vs. near-pass pairs
uv run hl diff T0001 T0002                                        # Sample-level fixed / regressed / persistent diff
uv run hl ablate --base a.py b.py c.py                            # Controlled 2x2 / multi-variant ablation
uv run hl freeze v1                                               # Export SHA-256-verified submission to freeze/v1/
```

## Non-Negotiable HL Invariants
1. **Sealed referee:** NEVER read, inspect, edit, or execute anything inside `referee/` during search.
2. **Pure runtime code:** `policy/current.py` must be deterministic, self-contained, and make zero LLM or neural-net calls.
3. **One hypothesis per trial:** Record what you expect to change *before* running `uv run hl eval`. Log falsified ideas in `@ledger/failed_directions.md`.
4. **2-round anti-tuning cap:** After 2 consecutive `--kind tune` rounds inside the same structure, pause, state the shared assumption in `@PLAN.md`, and run a falsifying probe or `--kind pivot`.
5. **Heed `OVERFIT WARNING`:** When `dev_train - dev_val > 0.08`, generalize rules (or shift from sender memorization to intent/header signals) before freezing.
6. **Compress on every new best:** Whenever a trial beats the current best, run a `--kind compress` pass to delete/merge redundant rules and confirm zero regression on dev and `@task/golden.json`.
7. **GPU / Browser offload:** Use `colab-dispatch` for GPU/TPU adapters and headless `/browser` checks for WebGL/UI policies.
8. **Git hygiene:** Work on focused feature or tournament branches (`hl/<round>-<branch>`), never force-push to `main`.
