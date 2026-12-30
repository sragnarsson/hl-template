# AGENTS.md — Heuristic Learning (HL) Operating Manual

This repository uses **Heuristic Learning (HL)**: an offline coding agent iteratively synthesizes, tests, and compresses pure-code policies in `@policy/current.py` without neural networks, gradient descent, or runtime LLM calls.

## Entry Points
- `@TASK.md` — frozen task contract (metric, runtime interface, hard constraints, caps).
- `@PLAN.md` — active hypotheses, shared structural assumptions, and compression log (never delete history).
- `@policy/current.py` — the runtime policy artifact (`decide(obs, state=None) -> (pred, diag)`).
- `@task/adapter.py` & `@task/golden.json` — deterministic dev split (optional `split="train"|"val"`, `check_invariants`, `MAX_P95_MS`/`MAX_AST_NODES`, `ALLOWED_IMPORTS`) + golden regressions.
- `@.agents/skills/explore-policy/SKILL.md` — mandatory failure-driven iteration & trigger→probe protocol.
- `@ledger/trials.jsonl`, `@ledger/failed_directions.md`, `@ledger/meta_rules.md` — persistent HL memory.
- `@meta/evaluate_template.py` — Meta-HL self-evaluation suite for evolving `hl-template` itself.

## Commands (Always Use `uv`)
```bash
uv sync                                                           # Install dev dependencies
uv run pytest                                                     # Framework unit & integration tests
uv run ruff check .                                               # Lint check
uv run python meta/evaluate_template.py                           # Meta-HL harness self-audit (18 probes; live Lean 4 & Quint if installed)
uv run hl eval --kind explore --hypothesis "Baseline"             # Exit 1 on golden/invariant fail (--allow-gate-fail); exit 2 on AST; --dry-run preflight
uv run hl status                                                  # Best trial, pass rates, invariants, overfit gaps, 2-round guardrail
uv run hl failures --split val --tag <tag>                        # Contrastive pairs, invariant counterexamples & collapsed-wire contrast
uv run hl trace T0001 <sample_id> --waypoints 12                  # Inspect one sample's downsampled mid-episode trace
uv run hl diff T0001 T0002                                        # Sample-level flips + golden/LOC/AST/byte deltas
uv run hl ablate --base a.py b.py c.py                            # Controlled 2x2 / multi-variant ablation (paths or trial IDs)
uv run hl restore best                                            # Byte-exact SHA-256 restore from ledger/policies/ (T0004|best|best-raw)
uv run hl freeze v1                                               # AST + SHA-256 export; verifies match with best_dev_trial (--force overrides)
```

## Non-Negotiable HL Invariants
1. **Sealed referee & AST firewall:** NEVER read, inspect, edit, or execute anything inside `referee/` during search. Policies pass a static pure-stdlib AST firewall (no `open`/`eval`/`exec`/`subprocess`/`os`/`referee` refs; extend safely via adapter `ALLOWED_IMPORTS`).
2. **Pure runtime code:** `policy/current.py` must be deterministic, self-contained, and make zero LLM or neural-net calls. Optionally emit `diagnostics["wires"]` during exploration (strip before `--kind compress`) for collapsed-wire contrast in `hl failures`.
3. **Formal gates (`hl/formal.py`, `hl/lift.py`):** Adapters may enforce `check_invariants(policy_mod)` (BFO `OlogSchema`/`PolySpec`, `Mat2`/`OrderedPair` EoP concepts, BFS state-invariants, `TrackedInt` ops), EoP caps (`MAX_AST_NODES`, `MAX_POLICY_BYTES`, `MAX_P95_MS`), and zero-translation-gap **Lean 4 `bv_decide`** / **Quint Apalache** proofs (`verify_lean_bitvec`, `verify_quint_spec`).
4. **One hypothesis per trial:** Record what you expect to change *before* running `uv run hl eval`. Log falsified ideas in `@ledger/failed_directions.md`.
5. **2-round anti-tuning cap:** After 2 consecutive `--kind tune` rounds inside the same structure, pause, state the shared assumption in `@PLAN.md`, and run a falsifying probe or `--kind pivot`.
6. **Heed `OVERFIT WARNING`:** When `dev_train - dev_val` exceeds `12%` relative (`max(1, |train|, |val|)`), check for train-split memorization or brittle thresholds before freezing.
7. **Compress on every new best:** Run `--kind compress` to prune/merge redundant rules and confirm zero regression on dev, `@task/golden.json`, and invariants (under tight trial budgets, defer compression until the main structural pivots stabilize).
8. **GPU / Browser offload:** Use `colab-dispatch` for GPU/TPU adapters and headless `/browser` checks for WebGL/UI policies.
9. **Git hygiene:** Work on focused feature or tournament branches (`hl/<round>-<branch>`), never force-push to `main`.
