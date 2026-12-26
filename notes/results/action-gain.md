# J185 · Scaling features to predict action effects

**The four-action planning test passed on all three seeds in both runs.** Scaling the hidden features according to the proposed action reached 1,502 of 1,536 goals (97.8%). Adding a learned offset reached 1,357 (88.3%). Scaling rescued 168 choices and lost 23. Both versions used the same 16,832 trainable parameters, initialization, shuffled training sequences and batch order.

At each step the predictor receives the proposed action and its own current state. A supplied search evaluates all 16 four-action strings from the same observation. It chooses the predicted endpoint nearest the goal. The simulator scores that choice, including alternative plans that finish within 0.10 of the goal. Plan distances are squared and rounded to eight decimals before scoring.

The [first fit](action-gain.json) and [independent retraining](action-gain-repeat.json) produced identical records on the same starts. The tables apply separately to each run. Each seed required 90% success and advantages of at least 15 percentage points over both greedy and shuffled choices and three points over the additive model.

Every action string appeared during training. New starting states were held out. Unseen action combinations, longer plans and choosing how to search remain open.

## Protocol & Scope
- Fresh seeds `[193, 194, 195]`, J171 nonlinear world + action `a in {-1, +1}` (`dx=0.4*a`, `dy=-0.3*a` mod `2pi`).
- State `64`, matched init per seed, trainable predictor + zero-init shared 128-vector `v` (`16832` params each).
- Arms: `additive` (`h + a*v`) vs `gain` (`h * (1 + a*v)`) pre-GELU.
- Training: `1024` starts (`64`/plan), `2000` Adam updates (`lr=0.001`), batch `32` sequences/step, 4-step MSE from `z0` only.
- Test: `512` starts (`32`/plan), endpoint tol `0.1` L2. Supplied search on familiar strings with new starts; no claim of autonomous search or general reasoning.

## Per-Seed Results

| Seed | Arm | Method | Success | Hidden Top-1 | Mean Rank | Ties | Final MSE |
|---:|:---|:---|---:|---:|---:|---:|---:|
| 193 | additive | learned | 447/512 (87.3%) | 433/512 (84.6%) | 1.203 | 0 | 0.000333 |
| 193 | additive | shuffled | 37/512 (7.2%) | 36/512 (7.0%) | 8.479 | 0 | - |
| 193 | additive | greedy | 134/512 (26.2%) | 121/512 (23.6%) | 3.633 | 0 | - |
| 193 | additive | oracle | 512/512 (100.0%) | 512/512 (100.0%) | 1.000 | 0 | - |
| 193 | gain | learned | 502/512 (98.0%) | 490/512 (95.7%) | 1.047 | 0 | 0.000082 |
| 193 | gain | shuffled | 37/512 (7.2%) | 36/512 (7.0%) | 8.361 | 0 | - |
| 193 | gain | greedy | 136/512 (26.6%) | 120/512 (23.4%) | 3.422 | 0 | - |
| 193 | gain | oracle | 512/512 (100.0%) | 512/512 (100.0%) | 1.000 | 0 | - |
| 194 | additive | learned | 464/512 (90.6%) | 443/512 (86.5%) | 1.178 | 0 | 0.000366 |
| 194 | additive | shuffled | 33/512 (6.4%) | 31/512 (6.1%) | 8.832 | 0 | - |
| 194 | additive | greedy | 129/512 (25.2%) | 121/512 (23.6%) | 3.779 | 0 | - |
| 194 | additive | oracle | 512/512 (100.0%) | 512/512 (100.0%) | 1.000 | 0 | - |
| 194 | gain | learned | 499/512 (97.5%) | 485/512 (94.7%) | 1.059 | 0 | 0.000091 |
| 194 | gain | shuffled | 30/512 (5.9%) | 27/512 (5.3%) | 8.756 | 0 | - |
| 194 | gain | greedy | 139/512 (27.1%) | 130/512 (25.4%) | 3.488 | 0 | - |
| 194 | gain | oracle | 512/512 (100.0%) | 512/512 (100.0%) | 1.000 | 0 | - |
| 195 | additive | learned | 446/512 (87.1%) | 417/512 (81.4%) | 1.229 | 0 | 0.000385 |
| 195 | additive | shuffled | 49/512 (9.6%) | 45/512 (8.8%) | 8.549 | 0 | - |
| 195 | additive | greedy | 120/512 (23.4%) | 106/512 (20.7%) | 3.965 | 0 | - |
| 195 | additive | oracle | 512/512 (100.0%) | 512/512 (100.0%) | 1.000 | 0 | - |
| 195 | gain | learned | 501/512 (97.9%) | 479/512 (93.6%) | 1.078 | 0 | 0.000089 |
| 195 | gain | shuffled | 49/512 (9.6%) | 45/512 (8.8%) | 8.525 | 0 | - |
| 195 | gain | greedy | 135/512 (26.4%) | 119/512 (23.2%) | 3.539 | 0 | - |
| 195 | gain | oracle | 512/512 (100.0%) | 512/512 (100.0%) | 1.000 | 0 | - |

## Pooled Results (3 seeds, 1536 queries)

| Arm | Method | Success | Hidden Top-1 | Mean Rank | Ties |
|:---|:---|---:|---:|---:|---:|
| additive | learned | 1357/1536 (88.3%) | 1293/1536 (84.2%) | 1.203 | 0 |
| additive | shuffled | 119/1536 (7.7%) | 112/1536 (7.3%) | 8.620 | 0 |
| additive | greedy | 383/1536 (24.9%) | 348/1536 (22.7%) | 3.792 | 0 |
| additive | oracle | 1536/1536 (100.0%) | 1536/1536 (100.0%) | 1.000 | 0 |
| gain | learned | 1502/1536 (97.8%) | 1454/1536 (94.7%) | 1.061 | 0 |
| gain | shuffled | 116/1536 (7.6%) | 108/1536 (7.0%) | 8.548 | 0 |
| gain | greedy | 410/1536 (26.7%) | 369/1536 (24.0%) | 3.483 | 0 |
| gain | oracle | 1536/1536 (100.0%) | 1536/1536 (100.0%) | 1.000 | 0 |

## Paired Wins / Losses (Pooled)

| Comparison | Wins | Losses |
|:---|---:|---:|
| gain_vs_additive | 168 | 23 |
| gain_vs_shuffled | 1388 | 2 |
| gain_vs_greedy | 1097 | 5 |

## Equivalent Plans (L2 <= 0.10)

- Seed 193: mean `1.121`, max `3`, queries with >1 `61/512`
- Seed 194: mean `1.131`, max `3`, queries with >1 `62/512`
- Seed 195: mean `1.145`, max `3`, queries with >1 `71/512`

## Gate Summary
- Distinct fitted predictors across all seeds/arms: `True`
- All seeds passed: `True`
- Roadmap 03 passed (gain arm): `True`

- Seed 193: PASS (split=True, matched_init=True, distinct=True, oracle=True, gain>=90=True, >=shuf+15pp=True, >=greedy+15pp=True, >=add+3pp=True, roadmap03=True)
- Seed 194: PASS (split=True, matched_init=True, distinct=True, oracle=True, gain>=90=True, >=shuf+15pp=True, >=greedy+15pp=True, >=add+3pp=True, roadmap03=True)
- Seed 195: PASS (split=True, matched_init=True, distinct=True, oracle=True, gain>=90=True, >=shuf+15pp=True, >=greedy+15pp=True, >=add+3pp=True, roadmap03=True)
