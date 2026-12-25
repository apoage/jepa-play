# J70: Ternary Query Ranker (Binary + 3-Class Synthetic Partitions)

## Summary

- Overall gate: **FAIL**
- Cost gate (both fits, both seeds): **FAIL**
- Stability gate (coef discrepancy <= `1.0e-06` and identical action sequences for 432 trials): **PASS**
- Training: `254` binary vectors (`51168` rows, `22396` groups) + `966` canonical 3-class partitions (`242032` rows, `109248` groups) at prices `[2, 8]` = `293200` total rows, `131644` groups (sizes `1..8`).
- Centering: J69 float64 per-group column-mean subtraction on full `153`-dim `X` (including intercept and quadratic columns) and `y`. No scaling, weighting, or tuning.
- Solver: unchanged J68 scoped `with jax.enable_x64():` reduced QR on `[X_c; sqrt(0.1)*I]` and `[y_c; 0]` + upper-triangular solve. No weights saved.
- Inference: unchanged raw J67 features and `J67.evaluate_seed`. No DP or teacher calls.

## Stability (Original vs Reversed Row Order)

- Max absolute coefficient discrepancy: `1.142e-09` (limit `1.0e-06`)
- Identical ranker actions across all 432 trials: `True` (seed 3: `216/216`, seed 4: `216/216`)
- Original fit: weight L2 norm `46.553150`, objective `25310.902989`, MSE `0.085587`, elapsed `3883.94 ms`
- Reversed fit: weight L2 norm `46.553150`, objective `25310.902989`, MSE `0.085587`, elapsed `313.29 ms`

## Cost and Accuracy

| Fit | Seed | Ranker exact | Ranker cost (% exact) | Exact cost | Trusted-only | Greedy (exact) | Ranker std/tr | 1st-act agree (rk / gr) | Passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| original | 3 | 216/216 | 1051 (106.92%) | 983 | 1080 | 1062 (216/216) | 291/152 | 54/135 (0.4) / 60/135 (0.4444) | False |
| original | 4 | 216/216 | 1041 (107.43%) | 969 | 1065 | 1060 (216/216) | 291/150 | 54/132 (0.4091) / 57/132 (0.4318) | False |
| reversed | 3 | 216/216 | 1051 (106.92%) | 983 | 1080 | 1062 (216/216) | 291/152 | 54/135 (0.4) / 60/135 (0.4444) | False |
| reversed | 4 | 216/216 | 1041 (107.43%) | 969 | 1065 | 1060 (216/216) | 291/150 | 54/132 (0.4091) / 57/132 (0.4318) | False |

## Paired Cost Comparison vs J69 (Original Fit)

| Seed | Subset | Trials | J70 cost | J69 cost | Delta (J70 - J69) | Wins | Losses | Ties |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | overall | 216 | 1051 | 1042 | +9 | 26 | 45 | 145 |
| 3 | 1-class | 81 | 0 | 0 | +0 | 0 | 0 | 81 |
| 3 | 2-class | 75 | 481 | 430 | +51 | 0 | 39 | 36 |
| 3 | 3-class | 60 | 570 | 612 | -42 | 26 | 6 | 28 |
| 4 | overall | 216 | 1041 | 1028 | +13 | 26 | 54 | 136 |
| 4 | 1-class | 84 | 0 | 0 | +0 | 0 | 0 | 84 |
| 4 | 2-class | 78 | 538 | 466 | +72 | 0 | 51 | 27 |
| 4 | 3-class | 54 | 503 | 562 | -59 | 26 | 3 | 25 |
| Total | overall | 432 | 2092 | 2070 | +22 | 52 | 99 | 281 |
| Total | 1-class | 165 | 0 | 0 | +0 | 0 | 0 | 165 |
| Total | 2-class | 153 | 1019 | 896 | +123 | 0 | 90 | 63 |
| Total | 3-class | 114 | 1073 | 1174 | -101 | 52 | 9 | 53 |

## Root-Class Breakdown

| Fit | Seed | Class | Trials | Ranker exact | Ranker cost | Exact cost | Greedy cost | Trusted-only cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| original | 3 | 2-class | 75 | 75/75 | 481 | 425 | 504 | 510 |
| original | 3 | 3-class | 60 | 60/60 | 570 | 558 | 558 | 570 |
| original | 4 | 2-class | 78 | 78/78 | 538 | 458 | 549 | 540 |
| original | 4 | 3-class | 54 | 54/54 | 503 | 511 | 511 | 525 |
| reversed | 3 | 2-class | 75 | 75/75 | 481 | 425 | 504 | 510 |
| reversed | 3 | 3-class | 60 | 60/60 | 570 | 558 | 558 | 570 |
| reversed | 4 | 2-class | 78 | 78/78 | 538 | 458 | 549 | 540 |
| reversed | 4 | 3-class | 54 | 54/54 | 503 | 511 | 511 | 525 |

## Gate Checks

| Check | orig s3 | orig s4 | rev s3 | rev s4 |
| --- | --- | --- | --- | --- |
| `ranker_exact_216` | True | True | True | True |
| `cost_le_105pct_exact` | False | False | False | False |
| `strictly_cheaper_than_trusted_only` | True | True | True | True |
| `strictly_cheaper_than_greedy` | True | True | True | True |
| `both_sources_used` | True | True | True | True |
| `finite` | True | True | True | True |
| `no_repeated_action` | True | True | True | True |
| `frozen_truth_verified` | True | True | True | True |
| `frozen_hyp_oracle_verified` | True | True | True | True |

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.ternary_ranker
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_ternary_ranker.py tests/test_relative_ranker.py
```

## Scope and Limitations

- Reused benchmarks: frozen J66 seeds 3 and 4 (216 trials/seed).
- Intentionally exhaustive structural pattern overlap: training enumerates all 254 binary vectors and all 966 canonical 3-class partitions of 8 positions.
- Held-out price only: trained at trusted prices 2 and 8; evaluated at trusted price 5 (standard=1).
- Explicit non-split masks and unanimity stopping.
- Simulated perfect atomic reads of regenerated directed edges.
- No generality or speedup claim. No weights saved.
