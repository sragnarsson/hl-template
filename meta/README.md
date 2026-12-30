# `meta/` — Applying Heuristic Learning to `hl-template` Itself (Meta-HL)

`meta/` turns **`sragnarsson/hl-template` itself** (`hl/*.py`, `AGENTS.md`, `.agents/skills/explore-policy/SKILL.md`) into the policy under optimization—using zero third-party orchestrators.

## Two Ways to Run Meta-HL

### 1. Fast Deterministic Harness Audit
Scores `hl-template` across **18 meta-probes** spanning 4 orthogonal regimes (`lunar_physics`, `shifting_triage`, `protocol_lease`, `bitvec_superopt`), AST purity firewall, EoP resource caps & algebraic concepts (`Mat2`, `OrderedPair`), typed BFO-Olog/`Poly` contracts, collapsed-wire contrast isolation, and zero-translation-gap **Lean 4 `bv_decide`** + **Quint/Apalache inductive verification** (`hl/lift.py`):

```bash
uv run python meta/evaluate_template.py
```

### 2. Live Agent A/B Meta-Tournament (Comparing Two Versions of `hl-template`)
To test whether an edit to `AGENTS.md`, `.agents/skills/explore-policy/SKILL.md`, or `hl/` actually makes a coding agent solve tasks better:

1. Create two isolated clones from two commits/branches (`template_a` vs. `template_b`).
2. Copy a dev meta-task (`lunar_physics.py`, `shifting_triage.py`, `protocol_lease.py`, or `bitvec_superopt.py`) into `task/adapter.py` in both clones.
3. Run a fresh coding-agent session in each clone with an identical trial budget (e.g., **6 trials**).
4. Freeze both winners (`uv run hl freeze meta-run`) and compare:
   - **Sealed held-out score** (primary)
   - **Formal safety / symmetry / equivalence pass rate**
   - **Generalization gap** (`dev_score - heldout_score`), **trials to threshold**, and **compressed policy AST/bytes**
5. Keep the template revision only if it beats the baseline across multiple tasks **and** compresses cleanly without bloating `AGENTS.md` or `SKILL.md`.
