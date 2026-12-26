# J246. Converging paths stress test for J245 meet-in-the-middle

**Overall gate:** FAIL

In the [initial run](converging-paths.json) and [repeat](converging-paths-repeat.json) on the same seeds, forward search solved all 968 reachable goals on merged graphs and rejected all 568 unreachable ones. Meeting halfway solved 26 of 968 (2.7%), abstained on 938 reachable goals and returned four wrong plans for reachable goals. It also accepted 11 unreachable goals. Thus 15 of its 41 accepted plans were wrong. Tables show the first run. Some control scores varied across runs.

Before thresholding, the highest-ranked plan reached 677 of 968 reachable goals in each run. Lowering the threshold alone cannot meet the required 95% success rate. Swapping keys and values can mix several predecessors or select a state when no predecessor exists. The experiment changes the graph distribution and does not isolate those mechanisms.

Each seed required at least 95% success on reachable goals, at most 1% acceptance on unreachable goals, at most 1% silent errors across all queries and a gap of at most two percentage points behind forward search. All prerequisites passed.

Uses unchanged J243 `train_seed` (256 parameters, frozen before test generation) and unchanged J245 `run_planners` (threshold `0.80`) on held-out layout only (512 graphs/seed, 1 goal/graph, exact 4-step horizon). Each merged graph redirects 6 second-in-pair sources per relation to match the first-in-pair's original destination (in-degree 2 for 6 nodes, 0 for 6 nodes).

> **Disclosure:** Fixed synthetic grammar, fixed threshold `0.80`, handwritten search, and new converging-path graph distribution. No speed claim or learned planning claim.

## Per-Seed Summary

| Seed | Variant | Reach | Unreach | Meet AccCorr | Fwd AccCorr | WrongInv Raw | Meet FalseAbst | Meet Wrong | Meet UnreachAcc | Meet SilentWrong/All | Δ(M-F) | Updates (M/F/W) |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 278 | original | 401 | 111 | 100.00% | 100.00% | 5.49% | 0.00% | 0.00% | 0.00% | 0.00% | +0.00pp | 12/30/12 |
| 278 | merged | 317 | 195 | 2.21% | 100.00% | 17.35% | 97.79% | 0.00% | 1.54% | 0.59% | -97.79pp | 12/30/12 |
| 279 | original | 430 | 82 | 100.00% | 100.00% | 4.65% | 0.00% | 0.00% | 0.00% | 0.00% | +0.00pp | 12/30/12 |
| 279 | merged | 317 | 195 | 2.52% | 100.00% | 17.03% | 96.85% | 0.63% | 2.05% | 1.17% | -97.48pp | 12/30/12 |
| 280 | original | 415 | 97 | 100.00% | 100.00% | 6.51% | 0.00% | 0.00% | 0.00% | 0.00% | +0.00pp | 12/30/12 |
| 280 | merged | 334 | 178 | 3.29% | 100.00% | 17.66% | 96.11% | 0.60% | 2.25% | 1.17% | -96.71pp | 12/30/12 |

## Gates and Reachability Shift

| Seed | Prereq | Pass | R->R | R->U | U->R | U->U | Changed |
|---:|:---:|:---:|---:|---:|---:|---:|---:|
| 278 | True | False | 249 | 152 | 68 | 43 | 220 |
| 279 | True | False | 266 | 164 | 51 | 31 | 215 |
| 280 | True | False | 278 | 137 | 56 | 41 | 193 |
