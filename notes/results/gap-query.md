# J62: Counterfactual Gap Querying

## Summary

- Overall gate: **PASS**
- Seeds: `[3, 4]`, query seed offset: `+11000` (36 stratified graphs, 2 goals, 3 conditions = 216 trials/seed)
- Explicit prior: original graph is one simple cycle with at most one missing interior edge.
- Truth scored against COMPLETE original directed reachability only after policy runs.

| Seed | Connected exact (S/C/U) | Offline non-GAP (cov) | Offline GAP | Offline mistakes | J61 blocked | Calls (vs 144) | Oracle match | Passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 216/216 (72/48/96) | 161 (0.745) | 55 | 0 | 16/16 | 55/144 (0.382) | True | True |
| 4 | 216/216 (72/48/96) | 161 (0.745) | 55 | 0 | 16/16 | 55/144 (0.382) | True | True |

## Controls and Costs

| Seed | Visible-only exact | Visible hidden endorsements | Always-fetch exact (calls) | Conn readouts (hyp) | Off readouts (hyp) | Always-fetch readouts |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | 168/216 | 16 | 216/216 (144) | 2030 (1311) | 1673 (1311) | 1086 |
| 4 | 168/216 | 16 | 216/216 (144) | 2014 (1295) | 1655 (1295) | 1080 |

## Goal Splits

| Seed | Goal | Trials | Conn exact | Conn calls | Off GAP | Off non-GAP | Off mistakes | Vis exact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | left | 108 | 108 | 27 | 27 | 81 | 0 | 84 |
| 3 | right | 108 | 108 | 28 | 28 | 80 | 0 | 84 |
| 4 | left | 108 | 108 | 28 | 28 | 80 | 0 | 84 |
| 4 | right | 108 | 108 | 27 | 27 | 81 | 0 | 84 |

## Gate Checks

| Check | Seed 3 | Seed 4 |
| --- | --- | --- |
| `connected_exact_216_of_216` | True | True |
| `zero_offline_mistakes_non_gap` | True | True |
| `all_16_j61_endorsements_blocked` | True | True |
| `requests_match_symbolic_oracle` | True | True |
| `requests_le_85pct_always_fetch` | True | True |
| `no_wrong_key` | True | True |
| `no_offline_access` | True | True |
| `perfect_atomic_reads` | True | True |
| `j61_integrity_adapted` | True | True |
| `stable_6_of_6` | True | True |
| `finite_and_zero_ties` | True | True |
| `leakage_passed` | True | True |

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.gap_query --data-root .data --checkpoint-root .checkpoints
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_gap_query.py tests/test_interior_gap.py
```

## Limitations

- Fixed synthetic two-route simple-cycle topology with explicit cycle prior (at most one missing interior edge).
- Hand-written counterfactual query strategy (no learning or tuning), reused J08 checkpoints (seeds 3 and 4).
- No general missing-fact detection, no speedup claim, no new user-facing response path.
