# Meta-Rules (Task-Independent Experiment Selection Heuristics)

> At the end of every HL milestone, distill one reusable experiment-selection rule (trigger, minimal check, boundary) that does not depend on this specific task's solution. Treat each entry as a hypothesis to test on the next project.

## Seed Meta-Rules (From `explore-policy`)
1. **Trigger:** Two consecutive tuning rounds only re-order existing candidates without closing the gap.
   - **Check:** Measure how many failing samples don't even contain the right answer in the candidate set.
   - **Boundary:** Fix feature extraction or candidate generation before touching ranking weights again.
2. **Trigger:** Combining two individually helpful mechanisms (`A` and `B`) destabilizes or shrinks total gain.
   - **Check:** Run a 2×2 ablation (`none`, `A`, `B`, `A+B`) at exact deployment precision on identical inputs.
   - **Boundary:** Keep only mechanisms that retain unique fixes in the full deployment setup.
