# J249. Learned first-action feasibility without enumerating plans

**Overall gate:** FAIL

In the [initial run](action-values.json) and [repeat](action-values-repeat.json) on the same seeds, fits 284 and 285 abstained on all 12,288 queries each. Their only exact predictions were empty action sets for unreachable goals. Fit 286 correctly identified both feasibility bits on every query, including all 8,725 reachable goals. The final training batch losses were about 0.49 for both failed fits and 0.0048 for the successful fit. Each seed changes multiple factors, so these runs cannot isolate the cause.

For each graph and start, all 12 goals were tested. The head predicts which first actions permit reaching a goal in exactly four steps. It abstains if neither score reaches 0.5. The evaluator alone enumerates the 16 plans at test time. Each seed and graph type required 95% exact action sets, 95% valid choices on reachable goals and each forced side, at most 1% unreachable acceptance and a 20 percentage point exact-set advantage over each control. All prerequisites passed. Tables show the first run.

Frozen J243 router (256 parameters) + separately trained 65-parameter shared scalar message head `g(c, p) = sigmoid(MLP([c, p]))` (`2 -> 16 tanh -> 1`, Glorot uniform, zero bias). Trained only on exact horizon `h in {1, 2, 3}` on original training graphs with an independent entity bank; tested at `h = 4` on held-out layout original and merged (converging-path) graphs.

> **Disclosure:** Fixed max pooling, supplied exact horizon `h`, and pairwise `O(C^2)` message cost per step (`24 x 24`). No claim of full plans, discovery, speed, or general language.

## Per-Seed Results

| Seed | Variant | Reach | Unreach | F0 | F1 | ExactSet | ReachValid | FalseAbst | Wrong | UnreachAcc | F0 Acc | F1 Acc | Untrained | h=1 | Pass |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 284 | original | 4865 | 1279 | 1558 | 1536 | 20.82% | 0.00% | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | 20.82% | 20.82% | False |
| 284 | merged | 3843 | 2301 | 933 | 910 | 37.45% | 0.00% | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | 37.45% | 37.45% | False |
| 285 | original | 4885 | 1259 | 1552 | 1532 | 20.49% | 0.00% | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | 29.31% | 20.49% | False |
| 285 | merged | 3830 | 2314 | 903 | 919 | 37.66% | 0.00% | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | 32.68% | 37.66% | False |
| 286 | original | 4899 | 1245 | 1539 | 1540 | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% | 100.00% | 100.00% | 29.62% | 19.92% | True |
| 286 | merged | 3826 | 2318 | 900 | 926 | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% | 100.00% | 100.00% | 32.55% | 38.15% | True |
