# AGENTS.md — Heuristic Learning (HL) Operating Manual

This repository uses **Heuristic Learning (HL)**: an offline coding agent iteratively synthesizes, tests, and compresses pure-code policies in `@policy/current.py` without neural networks, gradient descent, or runtime LLM calls.

## Entry Points
- `@TASK.md` — frozen task contract (metric, runtime interface, hard constraints, caps).
- `@PLAN.md` — active hypotheses, shared structural assumptions, and compression log (never delete history).
- `@policy/current.py` — the runtime policy artifact (`decide(obs, state=None) -> (pred, diag)`).
- `@task/adapter.py` & `@task/golden.json` — deterministic dev split + non-negotiable golden regressions.
- `@.agents/skills/explore-policy/SKILL.md` — mandatory failure-driven iteration & trigger→probe protocol.
- `@ledger/trials.jsonl`, `@ledger/failed_directions.md`, `@ledger/meta_rules.md` — persistent HL memory.

## Commands (Always Use `uv`)
```bash
uv sync                                                           # Install dev dependencies
uv run pytest                                                     # Framework unit & integration tests
uv run ruff check .                                               # Lint check
uv run hl eval --kind explore --hypothesis "Baseline"             # Run dev eval + golden checks + log trial
uv run hl status                                                  # Best trial, history, 2-round anti-tuning guardrail
uv run hl failures                                                # Contrastive failure vs. nearest passing pairs
uv run hl diff T0001 T0002                                        # Sample-level fixed / regressed / persistent diff
uv run hl freeze v1                                               # Export SHA-256-verified submission to freeze/v1/
```

## Non-Negotiable HL Invariants
1. **Sealed referee:** NEVER read, inspect, edit, or execute anything inside `referee/` during search.
2. **Pure runtime code:** `policy/current.py` must be deterministic, self-contained, and make zero LLM or neural-net calls.
3. **One hypothesis per trial:** Record what you expect to change *before* running `uv run hl eval`. Log falsified ideas in `@ledger/failed_directions.md`.
4. **2-round anti-tuning cap:** After 2 consecutive `--kind tune` rounds inside the same structure, pause, state the shared assumption in `@PLAN.md`, and run a falsifying probe or `--kind pivot`.
5. **Compress on every new best:** Whenever a trial beats the current best, run a `--kind compress` pass to delete/merge redundant rules and confirm zero regression on dev and `@task/golden.json`.
6. **GPU / Browser offload:** If a domain adapter needs NVIDIA GPU/TPU compute (e.g. Cycles/FLIP, vLLM, heavy closed-form fits), use `colab-dispatch`. For visual/WebGL policies, pair deterministic scripts with headless `/browser` checks.
7. **Git hygiene:** Work on focused feature or tournament branches (`hl/<round>-<branch>`), never force-push to `main`.
