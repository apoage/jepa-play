# J64: Partial Store — A Miss Need Not Mean Absence

## Summary

- Overall gate: **PASS**
- Seeds: `[3, 4]`, query seed offset: `+13000` (36 stratified graphs, `cut_both`, 2 goals, 3 conditions = 216 trials/seed, 576 hypotheticals/seed)
- Conditions: `complete`, `omit_first`, `omit_second` (at most one omitted edge; trusted hits; miss ambiguous).
- Control: unchanged J63 `adaptive` planner. Primary: explicit 24-world omission-aware planner.

| Seed | Primary match attainable | Wrong non-GAP | Complete exact | Omission non-GAP | Primary GAP | Primary calls (pred mean / act mean) | Scan-all | Control omit wrong non-GAP | Passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 216/216 | 0 | 72/72 | 90/144 | 54 | 260 (1.232 / 1.204) | 864 | 21 | True |
| 4 | 216/216 | 0 | 72/72 | 85/144 | 59 | 274 (1.287 / 1.268) | 864 | 21 | True |

## Scoring check

The first evaluator used the order of names in each sentence as the relationship direction. This misclassified store observations for rightward wording. Scoring now uses the directed gold edges. A separate regression test reconstructs each attainable answer by reversing the omitted edge and comparing both reachability results. The planner receives only the store response and the hypotheses derived from the visible prompt.

## Control Errors by Type

| Seed | Missed conflict | Wrong support | Wrong other non-GAP | Abstention (GAP) |
| --- | --- | --- | --- | --- |
| 3 | 16 | 0 | 5 | 39 |
| 4 | 16 | 0 | 5 | 39 |

## Path predictions for hypothetical completions

Each question and goal uses one set of eight completion predictions shared across both planners and all three store conditions. We charge each planner the full cost for each trial as if run separately. These counts exclude store calls and atomic reads.

| Seed | Executed once | Primary per condition | Control per condition | Primary total | Control total |
| --- | --- | --- | --- | --- | --- |
| 3 | 2234 | 2234 | 2234 | 6702 | 6702 |
| 4 | 2248 | 2248 | 2248 | 6744 | 6744 |

## Costs by Condition

| Seed | Condition | Trials | Primary match | Primary non-GAP / GAP | Primary calls (h/m) | Control wrong non-GAP | Control GAP | Control calls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | complete | 72 | 72 | 72 / 0 | 76 (63/13) | 0 | 0 | 74 |
| 3 | omit_first | 72 | 72 | 48 / 24 | 93 (43/50) | 10 | 16 | 69 |
| 3 | omit_second | 72 | 72 | 42 / 30 | 91 (35/56) | 11 | 23 | 71 |
| 4 | complete | 72 | 72 | 72 / 0 | 83 (67/16) | 0 | 0 | 82 |
| 4 | omit_first | 72 | 72 | 46 / 26 | 93 (45/48) | 11 | 17 | 73 |
| 4 | omit_second | 72 | 72 | 39 / 33 | 98 (39/59) | 10 | 22 | 78 |

## Gate Checks

| Check | Seed 3 | Seed 4 |
| --- | --- | --- |
| `primary_matches_attainable_216` | True | True |
| `primary_zero_wrong_non_gap` | True | True |
| `primary_complete_exact_72` | True | True |
| `primary_omission_non_gap_ge_60` | True | True |
| `primary_fewer_calls_than_scan_all` | True | True |
| `control_makes_wrong_non_gap_on_omissions` | True | True |
| `perfect_atomic_reads` | True | True |
| `j63_cut_integrity` | True | True |
| `stable_6_of_6` | True | True |
| `finite_and_zero_ties` | True | True |
| `all_576_hypotheses_match_oracle` | True | True |
| `leakage_passed` | True | True |

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.partial_store --data-root .data --checkpoint-root .checkpoints
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_partial_store.py tests/test_two_gaps.py
```

## Scope and Limitations

- Fixed synthetic two-route simple-cycle topology with explicit two-gap prior.
- Trusted hits and at most one omitted edge in the exact-pair store.
- Hand-written exhaustive planner over 24 worlds (no learning or tuning).
- Reused J08 checkpoints (seeds 3 and 4); no general safety or speedup claim.
