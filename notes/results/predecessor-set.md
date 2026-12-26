# J247. Predecessor-set reverse search vs collapsed control

**Overall gate:** PASS | **Branching benefit (>=20pp over collapse on merged, each seed):** True

In the [initial run](predecessor-set.json) and [repeat](predecessor-set-repeat.json) on the same seeds, keeping predecessors separate solved all 966 reachable goals on merged graphs and rejected all 570 unreachable goals. Averaging the retained keys solved one reachable goal. The earlier meet method solved 14. Forward search also solved all 966.

The comparison holds the thresholds fixed. A mean of two keys can fall below the next similarity threshold, ending that branch. Across 1,536 merged graphs per run, keeping states separate required 225,792 clause checks and 25,120 midpoint comparisons. Averaging used 149,760 and 116 respectively. Clause checks count one mask entry per action per clause, with value cosines shared between actions. This comparison does not establish a runtime advantage.

Each seed required at least 95% reachable success, at most 1% unreachable acceptance and at most 1% silent errors overall on both graph types, within two points below forward search. On merged graphs the required advantage over the earlier meet method was 40 percentage points. The separate branching test required 20 points over averaging.

Uses unchanged J243 `train_seed` (256 parameters, frozen before test generation) on held-out layout only (512 graphs/seed, 1 goal/graph, exact 4-step horizon) with exact J246 original vs merged paired intervention. Compares J245 `forward` and `meet` baselines against `set` (propagating each retained normalized key separately) and `collapse` (one normalized mean key per parent/action). Missing plan score sentinel is `-2.0`.

> **Disclosure:** Handwritten thresholds (`rel_prob > 0.5`, `val_cos >= 0.80`, accept `>= 0.80`) and handwritten branching over a fixed grammar and horizon. No speed claim or learned search claim.

## Per-Seed Results

| Seed | Variant | Planner | Reach | Unreach | AccCorr | FalseAbst | Wrong | UnreachAcc | SilentWrong/All |
|---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| 281 | original | forward | 408 | 104 | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 281 | original | meet | 408 | 104 | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 281 | original | set | 408 | 104 | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 281 | original | collapse | 408 | 104 | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 281 | merged | forward | 313 | 199 | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 281 | merged | meet | 313 | 199 | 1.28% | 98.08% | 0.64% | 0.50% | 0.59% |
| 281 | merged | set | 313 | 199 | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 281 | merged | collapse | 313 | 199 | 0.32% | 99.68% | 0.00% | 0.00% | 0.00% |
| 282 | original | forward | 418 | 94 | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 282 | original | meet | 418 | 94 | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 282 | original | set | 418 | 94 | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 282 | original | collapse | 418 | 94 | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 282 | merged | forward | 320 | 192 | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 282 | merged | meet | 320 | 192 | 1.25% | 98.75% | 0.00% | 1.04% | 0.39% |
| 282 | merged | set | 320 | 192 | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 282 | merged | collapse | 320 | 192 | 0.00% | 100.00% | 0.00% | 0.00% | 0.00% |
| 283 | original | forward | 409 | 103 | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 283 | original | meet | 409 | 103 | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 283 | original | set | 409 | 103 | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 283 | original | collapse | 409 | 103 | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 283 | merged | forward | 333 | 179 | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 283 | merged | meet | 333 | 179 | 1.80% | 97.60% | 0.60% | 1.68% | 0.98% |
| 283 | merged | set | 333 | 179 | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 283 | merged | collapse | 333 | 179 | 0.00% | 100.00% | 0.00% | 0.00% | 0.00% |

## Gates and Search Counts

| Seed | Prereq | Pass | Set-Meet (M) | Set-Collapse (M) | BranchBenefit | Set Depths (O) | Set Depths (M) | Set Empty/Multi (M) | Scans (M) | MidCmp (M) |
|---:|:---:|:---:|---:|---:|:---:|:---:|:---:|:---:|---:|---:|
| 281 | True | True | +98.72pp | +99.68pp | True | [512, 1024, 2048] | [512, 1044, 2078] | 1551/1561 | 74688 | 8312 |
| 282 | True | True | +98.75pp | +100.00pp | True | [512, 1024, 2048] | [512, 1044, 2058] | 1561/1551 | 74688 | 8232 |
| 283 | True | True | +98.20pp | +100.00pp | True | [512, 1024, 2048] | [512, 1080, 2144] | 1572/1612 | 76416 | 8576 |
