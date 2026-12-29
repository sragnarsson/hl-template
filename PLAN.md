# PLAN.md — Active Hypotheses, Assumptions & Compression Board

> Preserve history in this file. Never delete past hypotheses—mark them `confirmed`, `falsified`, or `superseded` with the corresponding trial ID.

## Current Best
- **Trial ID:** *(run `uv run hl status` after baseline)*
- **Structure:** Seed baseline (`policy/current.py`)
- **Primary Metric / Size:** *(recorded automatically in `ledger/trials.jsonl`)*

## Shared Structural Assumptions Under Test
*(Before exceeding 2 tuning rounds, list the assumptions shared by all recent candidates and design a probe to test them.)*
1. **Assumption A:** *(e.g., "Single threshold on feature X separates regimes 1 and 2.")*
   - **Falsifying probe:** *(Minimal experiment that disproves Assumption A and changes the next step.)*

## Active Hypothesis Queue
| ID | Kind (`explore`/`tune`/`pivot`/`compress`) | Hypothesis | Diverging Case (Where it differs from current best) | Status | Trial ID |
| :--- | :--- | :--- | :--- | :--- | :--- |
| H1 | `explore` | Establish reproducible seed baseline and inspect shared failures | All dev samples | `pending` | — |

## Compression & Refactoring Log
- Record every simplification pass that reduced bytes/AST nodes without regressing score or golden cases.
