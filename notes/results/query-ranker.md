# J67: Query Ranker — Learned Source and Pair Choice

## Summary

- Overall gate: **FAIL**
- Training: abstract 24-world schema, `254` nonconstant binary 8-outcome vectors, trusted prices `[2, 8]`, `22396` nonterminal subset counts summed over training tasks, `51168` training rows, `153` raw features (intercept + 16 base + 136 upper-triangular quadratic), JAX float32 ridge penalty `0.1` (unstandardized, incl. bias).
- Evaluation: J66 seeds 3 and 4, 216 trials/seed at held-out trusted price `5` (standard `1`), simulated pair responses from regenerated directed edges (perfect atomic reads assumed).
- Note: potential binary pattern overlap between synthetic 2-class training vectors and held-out 3-class evaluation hypotheses is acknowledged. Root 3-class counts are reported separately below.

| Seed | Ranker exact | Ranker cost (% exact) | Exact cost | Trusted-only cost | Greedy cost (exact) | Ranker std/tr | 1st-act agree (rk / gr) | Passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 216/216 | 1111 (113.02%) | 983 | 1080 | 1062 (216/216) | 351/152 | 54/135 (0.4) / 60/135 (0.4444) | False |
| 4 | 216/216 | 1095 (113.0%) | 969 | 1065 | 1060 (216/216) | 345/150 | 54/132 (0.4091) / 57/132 (0.4318) | False |

## Root Outcome Class Split

| Seed | Root distinct classes |
| --- | --- |
| 3 | `{'1': 81, '2': 75, '3': 60}` |
| 4 | `{'1': 84, '2': 78, '3': 54}` |

## Gate Checks

| Check | Seed 3 | Seed 4 |
| --- | --- | --- |
| `ranker_exact_216` | True | True |
| `cost_le_105pct_exact` | False | False |
| `strictly_cheaper_than_trusted_only` | False | False |
| `strictly_cheaper_than_greedy` | False | False |
| `both_sources_used` | True | True |
| `finite` | True | True |
| `no_repeated_action` | True | True |
| `frozen_truth_verified` | True | True |
| `frozen_hyp_oracle_verified` | True | True |

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.query_ranker
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_query_ranker.py tests/test_source_choice.py
```

## Scope and Limitations

- Independent simulation assumes perfect atomic reads of regenerated directed edges.
- Synthetic training uses only 2-class binary 8-outcome vectors at prices 2 and 8; price 5 is held out.
- Potential binary pattern overlap with 3-class evaluation hypotheses is disclosed.
- No learned stopping, generality, or speedup claim. No weights saved.

## Original three-class trials

| Seed | Trials | Ranker | Exact | Greedy | Trusted only |
| --- | --- | --- | --- | --- | --- |
| 3 | 60 | 630 | 558 | 558 | 570 |
| 4 | 54 | 557 | 511 | 511 | 525 |

## Independent rerun three-class trials

| Seed | Trials | Ranker | Exact | Greedy | Trusted only |
| --- | --- | --- | --- | --- | --- |
| 3 | 60 | 570 | 558 | 558 | 570 |
| 4 | 54 | 503 | 511 | 511 | 525 |

## Reproducibility check

The table above the gate checks uses the original fit. On an independent GPU run the ranker cost 1057 and 1050 for seeds 3 and 4. Both fits missed the 105% cost ceiling on both seeds. Only the rerun beat the greedy and trusted-only controls. All answers remained correct under explicit unanimity stopping.

The weight norm changed from 156.61 to 5601.32. A training-only float32 check found a maximum Gram diagonal of 105201408. Adding 0.1 left three diagonal entries unchanged after rounding. This implementation cannot reliably resolve the intended penalty. These results establish numerical instability and leave the underlying feature quality unresolved. The saved JSON includes both fits’ traces under the original fields and `rerun`. The command above generates one fit at a time.
