# J183 · Four-action plan selection from one observation

**Both runs missed the gate.** With exhaustive search over 16 action strings, the predictor reached 1,349 of 1,536 goals (87.8%). Greedy choice reached 336 (21.9%) and shuffled predictions reached 94 (6.1%). The required 15-point advantage held on all seeds. Only seed 192 cleared 90% success. Seeds 190 and 191 fell 18 and 17 successes short of the required 461.

The predictor received the starting observation and proposed actions. The scorer compared predicted endpoints to the goal. The simulator then determined success, including 74 successful choices that differed from the hidden plan. Search was supplied. The training set included every action string, so this measures transfer to new starts with familiar strings.

[First fit](action-plans.json) and [independent repeat](action-plans-repeat.json) produced identical records on the same starts. Tables apply to each run. After training, an exact split audit corrected seed 192’s reported minimum from 0.0001068665 to 0.0001211762. Both exceed the 0.000001 cutoff. Intermediate greedy ties were unrecorded and are marked n/a. Greedy chose −1 on ties. Other ties refer to plan distances rounded to eight decimals. These reporting corrections left every choice and gate unchanged.

## Protocol & Scope
- Fresh seeds `[190, 191, 192]`, J171 nonlinear world + action `a in {-1, +1}` (`dx=0.4*a`, `dy=-0.3*a` mod `2pi`).
- State `64`, trainable predictor + shared action vector `v` (`16832` params).
- Training: `1024` independent starts (`64` per plan), `2000` Adam updates (`lr=0.001`), batch `32` sequences/step, MSE over 4 steps from `z0` only.
- Test: `512` starts (`32` per hidden plan), fixed endpoint tolerance `0.1` L2. Exhaustive search is supplied; no claim of autonomous search or general reasoning.

## Per-Seed Results

| Seed | Split | Method | Success | Hidden Top-1 | Mean Rank | Ties | Final MSE |
|---:|:---:|:---|---:|---:|---:|---:|---:|
| 190 | PASS | learned | 443/512 (86.5%) | 420/512 (82.0%) | 1.254 | 0 | 0.000326 |
| 190 | PASS | shuffled | 32/512 (6.2%) | 31/512 (6.1%) | 8.510 | 0 | - |
| 190 | PASS | greedy | 130/512 (25.4%) | 122/512 (23.8%) | 3.613 | n/a | - |
| 190 | PASS | oracle | 512/512 (100.0%) | 512/512 (100.0%) | 1.000 | 0 | - |
| 191 | PASS | learned | 444/512 (86.7%) | 424/512 (82.8%) | 1.256 | 0 | 0.000376 |
| 191 | PASS | shuffled | 28/512 (5.5%) | 26/512 (5.1%) | 8.879 | 0 | - |
| 191 | PASS | greedy | 103/512 (20.1%) | 93/512 (18.2%) | 3.928 | n/a | - |
| 191 | PASS | oracle | 512/512 (100.0%) | 512/512 (100.0%) | 1.000 | 0 | - |
| 192 | PASS | learned | 462/512 (90.2%) | 431/512 (84.2%) | 1.197 | 0 | 0.000284 |
| 192 | PASS | shuffled | 34/512 (6.6%) | 30/512 (5.9%) | 8.729 | 0 | - |
| 192 | PASS | greedy | 103/512 (20.1%) | 93/512 (18.2%) | 3.900 | n/a | - |
| 192 | PASS | oracle | 512/512 (100.0%) | 512/512 (100.0%) | 1.000 | 0 | - |

## Pooled Results (3 seeds, 1536 queries)

| Method | Success | Hidden Top-1 | Mean Rank | Ties |
|:---|---:|---:|---:|---:|
| learned | 1349/1536 (87.8%) | 1275/1536 (83.0%) | 1.236 | 0 |
| shuffled | 94/1536 (6.1%) | 87/1536 (5.7%) | 8.706 | 0 |
| greedy | 336/1536 (21.9%) | 308/1536 (20.1%) | 3.814 | n/a |
| oracle | 1536/1536 (100.0%) | 1536/1536 (100.0%) | 1.000 | 0 |

## Paired Wins / Losses (Pooled)

| Comparison | Wins | Losses |
|:---|---:|---:|
| learned_vs_shuffled | 1268 | 13 |
| learned_vs_greedy | 1043 | 30 |

## Equivalent Plans (L2 <= 0.10)

- Seed 190: mean `1.125`, max `3`, queries with >1 `56/512`
- Seed 191: mean `1.111`, max `3`, queries with >1 `55/512`
- Seed 192: mean `1.166`, max `5`, queries with >1 `72/512`

## Gate Summary
- Distinct fitted predictors across all seeds: `True`
- All seeds passed: `False`

- Seed 190: FAIL (split=True, distinct=True, oracle=True, learned>=90=False, >shuf+15pp=True, >greedy+15pp=True)
- Seed 191: FAIL (split=True, distinct=True, oracle=True, learned>=90=False, >shuf+15pp=True, >greedy+15pp=True)
- Seed 192: PASS (split=True, distinct=True, oracle=True, learned>=90=True, >shuf+15pp=True, >greedy+15pp=True)
