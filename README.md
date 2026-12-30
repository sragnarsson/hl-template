# `hl-template` — Universal Heuristic Learning (HL) Template

A domain-agnostic starter repository for **Heuristic Learning (HL)**: using coding agents to iteratively synthesize, verify, and compress **pure-code policies** (zero neural networks, zero backpropagation, zero LLM tokens at runtime) from structured task feedback.

Inspired by Jiayi Weng's [*Learning Beyond Gradients*](https://trinkle23897.github.io/learning-beyond-gradients/) and [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) (including the `explore-policy` protocol), adapted for frictionless local and cloud agent execution with `uv`.

---

## Why a Template Repo (Not Just a `policy.py`)?

A durable Heuristic System requires six pieces wired together from day one:
1. **Frozen Contract ([`TASK.md`](TASK.md))** — locks the runtime interface, resource limits, and leakage bans.
2. **Domain Adapter ([`task/adapter.py`](task/adapter.py))** — the *only* file you swap to plug in a new problem.
3. **Pure-Code Policy ([`policy/current.py`](policy/current.py))** — the standalone runtime artifact.
4. **Dual Ledger ([`ledger/`](ledger/))** — append-only `trials.jsonl` + `summary.csv` + per-sample diagnostic traces (`ledger/traces/`), `failed_directions.md`, and `meta_rules.md`.
5. **Contrastive Diffing & 2-Round Anti-Tuning Guardrail (`hl` CLI)** — automatically computes *fixed vs. regressed vs. persistent failures*, tracks bytes/AST/latency, enforces `task/golden.json` regressions, and flags when you've tuned the same structure twice without testing underlying assumptions.
6. **Sealed Held-Out Referee ([`referee/`](referee/))** — blind final scoring over SHA-256-verified frozen artifacts (`freeze/<name>/`).

---

## Quickstart (Out-of-the-Box Runnable Demo)

```bash
# 1. Clone into a new project
git clone https://github.com/sragnarsson/hl-template.git my-hl-project
cd my-hl-project

# 2. Install dev tools via uv
uv sync

# 3. Run the baseline evaluation on the bundled demo task
uv run hl eval --kind explore --hypothesis "Seed baseline policy"

# 4. Inspect status, failures, and 2-round guardrail
uv run hl status

# 5. Edit policy/current.py, re-evaluate, and diff sample-by-sample
uv run hl eval --kind pivot --hypothesis "Separate regime B via ratio + hysteresis"
uv run hl diff T0001 T0002

# 6. Compress/simplify on a new best, then freeze for blind referee scoring
uv run hl eval --kind compress --hypothesis "Inline helper and prune dead branch"
uv run hl freeze v1
uv run python referee/evaluate_heldout.py freeze/v1
```

---

## Adapting to Any New Project (3 Steps)

1. **Edit [`TASK.md`](TASK.md):** Define the metric, runtime interface, hard constraints, and latency/size caps.
2. **Swap [`task/adapter.py`](task/adapter.py) & [`task/golden.json`](task/golden.json):** Implement `load_dev_samples()`, `score_sample(sample, output)`, and optional `nearest_passing_context(...)`.
3. **Seal [`referee/evaluate_heldout.py`](referee/evaluate_heldout.py):** Point it at your held-out split/seeds and keep `referee/` off-limits to search agents.

### Domain Adapter Recipes
| Domain | `policy/current.py` | `task/adapter.py` Dev Harness | Held-Out Referee |
| :--- | :--- | :--- | :--- |
| **RLM / LLM Routing & Caching** | Deterministic router, chunker, verifier, or cache policy | Frozen dev Q&A/code eval set (accuracy + token cost) | Separate held-out benchmark split |
| **Local LLM / Kernel Serving** | Sampling, speculative acceptance, KV eviction, or kernel selector | GPU benchmark harness via `colab-dispatch` + correctness check | Unseen prompt lengths & batch profiles |
| **Robotics / Games / Control** | Compact state machine, CPG, MPC, or phase-synced pose loop | Batch simulator (`mujoco`, `envpool`, custom physics) on dev seeds | Disjoint evaluation seeds (`referee/`) |
| **3D / Blender / WebGL QA** | Parametric scene/lighting/camera/motion script | FLIP perceptual QA on Colab GPU or headless `/browser` assertions | Unseen camera angles / viewport sizes |
| **CRM / Inbox / PKB Triage** | Deterministic classifier, header/thread rules, entity dedup | Labeled gold dev set of emails/records (precision + recall) | Held-out time window of unseen messages |

---

## Multi-Branch Tournament Workflow (Optional)

For harder tasks (like Weng's 4-choose-1 ImageNet rounds):
```bash
git checkout -b hl/round1-branch-a   # Repeat for b, c, d from the same seed commit
# Run independent agent sessions; compare dev scores & golden regressions
uv run hl diff <best_a> <best_b>
# Merge winner, compress, and start round 2 from the winner
```

## Meta-HL: Evolving `hl-template` Itself

You can apply Heuristic Learning directly to **`hl-template` itself** (`hl/*.py`, `AGENTS.md`, `SKILL.md`) with zero third-party dependencies (`dependencies = []`):

```bash
# Score the template repo across 18 deterministic meta-probes (4 domains + live Lean 4 & Quint if installed)
uv run python meta/evaluate_template.py

# Run controlled 2x2 / multi-variant ablations (paths or recorded trial IDs)
uv run hl ablate --base policy_base.py policy_a.py policy_b.py policy_ab.py

# Restore policy/current.py byte-for-byte from a SHA-256-verified snapshot
uv run hl restore best
```

## Formal Methods Plug-In APIs (`hl/formal.py` & `hl/lift.py`)

Any `task/adapter.py` may expose `check_invariants(policy_module) -> list[SampleOutcome]`, EoP caps (`MAX_AST_NODES`, `MAX_POLICY_BYTES`, `MAX_P95_MS`), and `ALLOWED_IMPORTS` — all **zero-dependency** (`dependencies = []`):

- **`hl/formal.py` (Gate 1 fast stdlib checks):** `check_bfo_symmetry`, `check_state_invariants` (BFS shortest counterexample traces), `TrackedInt` + `check_equivalence_and_ops`, Stepanov EoP concept models (`Mat2`, `OrderedPair`, `check_eop_concept`), and typed BFO-Olog / Polynomial Functor contracts (`OlogSchema`, `PolySpec`, `check_olog_and_poly`).
- **`hl/lift.py` (Gate 3 zero-translation-gap AST lifters):** Mechanically lifts `policy/current.py`'s exact AST into **Lean 4 `BitVec 64` + `bv_decide` + `#print axioms`** (`verify_lean_bitvec`, zero `sorryAx`) and **Quint `.qnt` + Apalache BMC / 1-step unbounded induction** (`verify_quint_spec`, with ITF counterexample extraction). Unsupported AST constructs fail fast with `PolicyLiftError`.

```python
from hl.lift import BitVecParam, verify_lean_bitvec, verify_quint_spec

# 1. Universal BitVec 64 equivalence proof (zero translation gap, checks #print axioms)
outcomes = verify_lean_bitvec(Path("policy/current.py"), params, spec_lean_body=spec_lean)

# 2. Symbolic Quint/Apalache BMC + 1-step unbounded inductive proof + non-starvation
outcomes = verify_quint_spec(
    Path("policy/current.py"),
    Path("meta/specs/protocol_lease.qnt").read_text(),
    obs_fields,
    invariants=("inv_inductive", "inv_non_starvation"),
    inductive_init="init_inductive",
)
```

See [`meta/README.md`](meta/README.md) for the live A/B agent meta-tournament protocol comparing two branches of `hl-template` on identical tasks and trial budgets.

## Directory Layout

- `AGENTS.md` — concise operating manual for local & cloud coding agents.
- `.agents/environment.json` — idempotent `uv` environment setup.
- `.agents/skills/explore-policy/SKILL.md` — reusable Heuristic Learning protocol & trigger→probe table.
- `hl/` — core zero-dependency HL framework (`protocol.py`, `formal.py`, `lift.py`, `ledger.py`, `harness.py`, `cli.py`).
- `meta/` — Meta-HL harness (`evaluate_template.py`, `specs/protocol_lease.qnt`, `tasks/{lunar_physics,shifting_triage,protocol_lease,bitvec_superopt}.py`).
- `task/` — swappable domain adapter & `golden.json` regressions.
- `policy/` — runtime-only code policy (`current.py`).
- `ledger/` — persistent memory (`trials.jsonl`, `summary.csv`, `failed_directions.md`, `meta_rules.md`; local `traces/`, `policies/`, & `invariants/` ignored by git).
- `freeze/` — immutable SHA-256-stamped submissions.
- `referee/` — sealed held-out evaluation (forbidden during search).
