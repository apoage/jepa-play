# J245. Meet-in-the-middle planning via frozen K/V swap

**Overall gate:** PASS

In the [initial run](meet-goal.json) and [repeat](meet-goal-repeat.json) on the same seeds, both planners solved all 1,243 reachable goals and abstained on all 293 unreachable goals. The two planners picked different valid solutions for 330 goals in the first run and 327 in the repeat. Running the forward transition from the goal without reversing keys and values solved only 80 and 79 reachable goals respectively before thresholding. Tables show the first run. Changed counts include rejected candidates. AltCorr counts distinct accepted solutions.

For a single goal, expanding two levels from each end costs 6 + 6 updates, a 60% reduction from 30. The method still compares all 16 paths. Each seed required at least 300 reachable and 50 unreachable goals, at least 95% reachable success and at most 1% unreachable acceptance for each planner. The meet result had to stay within two percentage points of forward search and beat the raw wrong-inverse control by at least 40 points.

Uses unchanged J243 `train_seed` (256 parameters, frozen before test generation) on held-out layout only (512 graphs/seed, 1 uniformly sampled goal/graph including start, exact 4-step horizon). Compares meet-in-the-middle (`12` state updates/query, swapped K/V from goal, reversed suffix bits), forward-only 4-step tree (`30` updates/query), and wrong-inverse control (`12` updates/query, forward K/V from goal). All planners make `16` cosine comparisons and abstain below `0.80`.

> **Disclosure:** Cost applies per isolated single-goal query; for all 12 goals simultaneously, the forward-only tree amortizes across goals. Relies on bijective relations, fixed synthetic grammar, exact 4-step horizon, and handwritten search. No speed claim or learned planning claim.

## Per-Seed Results

| Seed | Reach | Unreach | Meet AccCorr | Fwd AccCorr | WrongInv Raw | Meet UnreachAcc | Fwd UnreachAcc | Δ(M-F) | Δ(M-Wraw) | Changed | AltCorr | Updates (M/F/W) | Pass |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| 275 | 423 | 89 | 100.00% | 100.00% | 3.78% | 0.00% | 0.00% | +0.00pp | +96.22pp | 188 | 102 | 12/30/12 | True |
| 276 | 419 | 93 | 100.00% | 100.00% | 6.68% | 0.00% | 0.00% | +0.00pp | +93.32pp | 190 | 107 | 12/30/12 | True |
| 277 | 401 | 111 | 100.00% | 100.00% | 8.98% | 0.00% | 0.00% | +0.00pp | +91.02pp | 228 | 121 | 12/30/12 | True |

## Per-Seed Counts

| Seed | Planner | AccCorr | FalseAbst | Wrong | UnreachAcc | RawReachOK |
|---:|:---|---:|---:|---:|---:|---:|
| 275 | meet | 423 | 0 | 0 | 0 | 423 |
| 275 | forward | 423 | 0 | 0 | 0 | 423 |
| 275 | wrong_inverse | 11 | 122 | 290 | 51 | 16 |
| 276 | meet | 419 | 0 | 0 | 0 | 419 |
| 276 | forward | 419 | 0 | 0 | 0 | 419 |
| 276 | wrong_inverse | 12 | 120 | 287 | 53 | 28 |
| 277 | meet | 401 | 0 | 0 | 0 | 401 |
| 277 | forward | 401 | 0 | 0 | 0 | 401 |
| 277 | wrong_inverse | 18 | 124 | 259 | 60 | 36 |
