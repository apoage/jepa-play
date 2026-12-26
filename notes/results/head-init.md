# J250. Isolate source of J249 collapse (3x3 world x head-init cross)

**Overall gate:** PASS

Training diagnosis only (4096 original training graphs per world, original sampled train goals, exact horizons `h in {1, 2, 3}`). One J243 router fit and frozen per world; all 9 head fits frozen before diagnostic scoring. No test generation, teacher, or store.

| World | Init | Class | h1 Exact | h1 RV | h2 Exact | h2 RV | h3 Exact | h3 RV | Pool Empty | Pool PosRec | Last Loss |
|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 284 | 284 | collapsed | 83.59% | 0.00% | 68.21% | 0.00% | 46.26% | 0.00% | 100.00% | 0.00% | 0.49448 |
| 284 | 285 | collapsed | 83.59% | 0.00% | 68.21% | 0.00% | 46.26% | 0.00% | 100.00% | 0.00% | 0.49384 |
| 284 | 286 | learned | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 66.02% | 100.00% | 0.00550 |
| 285 | 284 | collapsed | 83.47% | 0.00% | 68.90% | 0.00% | 46.12% | 0.00% | 100.00% | 0.00% | 0.49070 |
| 285 | 285 | collapsed | 83.47% | 0.00% | 68.90% | 0.00% | 46.12% | 0.00% | 100.00% | 0.00% | 0.49066 |
| 285 | 286 | learned | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 66.16% | 100.00% | 0.00542 |
| 286 | 284 | collapsed | 82.76% | 0.00% | 69.17% | 0.00% | 45.41% | 0.00% | 100.00% | 0.00% | 0.48647 |
| 286 | 285 | collapsed | 82.76% | 0.00% | 69.17% | 0.00% | 45.41% | 0.00% | 100.00% | 0.00% | 0.48617 |
| 286 | 286 | learned | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 65.78% | 100.00% | 0.00480 |

## Replication and limits

Both the [original](head-init.json) and [repeat](head-init-repeat.json) passed
separately. The table shows the original run. Last losses varied slightly.
Every thresholded prediction agreed. RV counts valid first actions among
reachable goals, with abstentions counted as failures. Pool PosRec measures
recall across positive action bits over all three horizons.

Within every fixed world, initializations 284 and 285 always abstained.
Initialization 286 learned every training label. This isolates an effect of
initial weights on fitting these three worlds. It does not estimate the
success rate on new seeds or show that changing initialization repairs
held-out planning. Only 286 initially gave a higher score to a matching
entity than an orthogonal one at p=1. That is a hypothesis for intervention.
