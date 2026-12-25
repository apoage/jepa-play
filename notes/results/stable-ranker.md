# J68: Stable Query Ranker (Scoped Float64 Reduced QR)

## Summary

- Overall gate: **FAIL**
- Cost gate (both fits, both seeds): **FAIL**
- Stability gate (coef discrepancy <= `1e-06` and identical action sequences for 432 trials): **PASS**
- Training: exact `J67.build_synthetic_training_set`, `254` nonconstant binary 8-outcome vectors, trusted prices `[2, 8]`, `22396` nonterminal subsets summed, `51168` rows, `153` raw features, unstandardized ridge penalty `0.1` (incl. bias).
- Solver: scoped `with jax.enable_x64():`, reduced QR of `[X; sqrt(0.1)*I]` and `[y; 0]`, upper-triangular solve. No normal equations, no scaling, no tuning, no saved weights.
- Evaluation: frozen J66 seeds 3 and 4, 216 trials/seed at held-out trusted price `5` (standard `1`), scored via unchanged `J67.evaluate_seed` with float64 weights.

## Stability (Original vs Reversed Row Order)

- Max absolute coefficient discrepancy: `1.901e-10` (limit `1.0e-06`)
- Identical ranker actions across all 432 trials: `True` (seed 3: `216/216`, seed 4: `216/216`)
- Original fit: weight L2 norm `52.371754`, objective `19231.368414`, MSE `0.370487`, elapsed `1586.64 ms`
- Reversed fit: weight L2 norm `52.371754`, objective `19231.368414`, MSE `0.370487`, elapsed `104.77 ms`

## Cost and Accuracy

| Fit | Seed | Ranker exact | Ranker cost (% exact) | Exact cost | Trusted-only | Greedy (exact) | Ranker std/tr | 1st-act agree (rk / gr) | J67 orig | J67 rerun | Passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| original | 3 | 216/216 | 1056 (107.43%) | 983 | 1080 | 1062 (216/216) | 296/152 | 54/135 (0.4) / 60/135 (0.4444) | 1111 | 1057 | False |
| original | 4 | 216/216 | 1021 (105.37%) | 969 | 1065 | 1060 (216/216) | 271/150 | 54/132 (0.4091) / 57/132 (0.4318) | 1095 | 1050 | False |
| reversed | 3 | 216/216 | 1056 (107.43%) | 983 | 1080 | 1062 (216/216) | 296/152 | 54/135 (0.4) / 60/135 (0.4444) | 1111 | 1057 | False |
| reversed | 4 | 216/216 | 1021 (105.37%) | 969 | 1065 | 1060 (216/216) | 271/150 | 54/132 (0.4091) / 57/132 (0.4318) | 1095 | 1050 | False |

## Three-Class Trials

| Fit | Seed | Trials | Ranker exact | Ranker cost | Exact cost | Greedy cost | Trusted-only cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| original | 3 | 60 | 60/60 | 626 | 558 | 558 | 570 |
| original | 4 | 54 | 54/54 | 555 | 511 | 511 | 525 |
| reversed | 3 | 60 | 60/60 | 626 | 558 | 558 | 570 |
| reversed | 4 | 54 | 54/54 | 555 | 511 | 511 | 525 |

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
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.stable_ranker
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_stable_ranker.py tests/test_query_ranker.py
```

## Scope and Limitations

- Explicit unanimity stopping, simulated perfect atomic reads of regenerated directed edges, synthetic 2-class training at prices 2 and 8, frozen J66 traces, and known prior.
- No claims of learned stopping, generality, or speedup. No weights saved.
