# J69: Relative Query Ranker (Within-Decision Centered Ridge)

## Summary

- Overall gate: **FAIL**
- Cost gate (both fits, both seeds): **FAIL**
- Stability gate (coef discrepancy <= `1.0e-06` and identical action sequences for 432 trials): **PASS**
- Training: exact J67 synthetic set (`254` binary vectors, prices `[2, 8]`, `51168` rows verified equal to J67, `22396` per-mask groups within vector and price, group sizes `1..8`).
- Centering: float64 per-group column-mean subtraction on full `153`-dim `X` (including intercept and quadratic columns) and `y`. No scaling, weighting, or tuning.
- Solver: unchanged J68 scoped `with jax.enable_x64():` reduced QR on `[X_c; sqrt(0.1)*I]` and `[y_c; 0]` + upper-triangular solve. No weights saved.
- Inference: unchanged raw J67 features and `J67.evaluate_seed` (group mean subtraction cancels between candidate scores). No DP or teacher calls.

## Stability (Original vs Reversed Row Order)

- Max absolute coefficient discrepancy: `1.421e-10` (limit `1.0e-06`)
- Identical ranker actions across all 432 trials: `True` (seed 3: `216/216`, seed 4: `216/216`)
- Original fit: weight L2 norm `25.338000`, objective `5691.554956`, MSE `0.109978`, elapsed `1601.92 ms`
- Reversed fit: weight L2 norm `25.338000`, objective `5691.554956`, MSE `0.109978`, elapsed `74.66 ms`

## Cost and Accuracy

| Fit | Seed | Ranker exact | Ranker cost (% exact) | Exact cost | Trusted-only | Greedy (exact) | Ranker std/tr | 1st-act agree (rk / gr) | Passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| original | 3 | 216/216 | 1042 (106.0%) | 983 | 1080 | 1062 (216/216) | 252/158 | 54/135 (0.4) / 60/135 (0.4444) | False |
| original | 4 | 216/216 | 1028 (106.09%) | 969 | 1065 | 1060 (216/216) | 233/159 | 54/132 (0.4091) / 57/132 (0.4318) | False |
| reversed | 3 | 216/216 | 1042 (106.0%) | 983 | 1080 | 1062 (216/216) | 252/158 | 54/135 (0.4) / 60/135 (0.4444) | False |
| reversed | 4 | 216/216 | 1028 (106.09%) | 969 | 1065 | 1060 (216/216) | 233/159 | 54/132 (0.4091) / 57/132 (0.4318) | False |

## Paired Cost Comparison vs J68 (Original Fit)

| Seed | J69 cost | J68 cost | Delta (J69 - J68) | Wins | Losses | Ties |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | 1042 | 1056 | -14 | 34 | 8 | 174 |
| 4 | 1028 | 1021 | +7 | 28 | 9 | 179 |
| Total | 2070 | 2077 | -7 | 62 | 17 | 353 |

## Three-Class Trials

| Fit | Seed | Trials | Ranker exact | Ranker cost | Exact cost | Greedy cost | Trusted-only cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| original | 3 | 60 | 60/60 | 612 | 558 | 558 | 570 |
| original | 4 | 54 | 54/54 | 562 | 511 | 511 | 525 |
| reversed | 3 | 60 | 60/60 | 612 | 558 | 558 | 570 |
| reversed | 4 | 54 | 54/54 | 562 | 511 | 511 | 525 |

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
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.relative_ranker
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_relative_ranker.py tests/test_stable_ranker.py tests/test_query_ranker.py
```

## Scope and Limitations

- Reused benchmarks: frozen J66 seeds 3 and 4 (216 trials/seed).
- Binary pattern overlap: synthetic training uses only 2-class binary 8-outcome vectors; potential overlap with 3-class evaluation hypotheses is disclosed.
- Held-out price: trained at trusted prices 2 and 8; evaluated at trusted price 5 (standard=1).
- Explicit non-split masks and unanimity stopping.
- Simulated perfect atomic reads of regenerated directed edges.
- No generality or speedup claim. No weights saved.
