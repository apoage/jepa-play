# J65: Flipped Store — When an Available Fact Is Wrong

## Summary

- Overall gate: **PASS**
- Seeds: `[3, 4]`, query seed offset: `+14000` (36 stratified graphs, `cut_both`, 2 goals, 3 conditions = 216 trials/seed, 576 hypotheticals/seed)
- Conditions: `intact`, `flip_first`, `flip_second` (at most one reversed cross link; trusted absence; hit direction may be flipped).
- Control: unchanged J63 `adaptive` planner. Primary: explicit 24-world flip-aware planner reusing J64 optimal planner.

| Seed | Primary match attainable | Wrong non-GAP | Intact exact / GAP | Flip non-GAP | Primary calls (pred mean / act mean) | Scan-all | Control flip MC / FS (overlap) | Passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 216/216 | 0 | 35/72 (37 GAP) | 55/144 | 143 (0.667 / 0.662) | 864 | 32 / 18 (16) | True |
| 4 | 216/216 | 0 | 35/72 (37 GAP) | 55/144 | 140 (0.667 / 0.648) | 864 | 32 / 18 (16) | True |

## Primary Resolved Outcomes by Class

| Seed | SUPPORT | CONFLICT | UNPROVEN | GAP |
| --- | --- | --- | --- | --- |
| 3 | 9 | 0 | 81 | 126 |
| 4 | 9 | 0 | 81 | 126 |

## Control Confusion Matrix (Flips Only: True vs Predicted)

| Seed | True | SUPPORT | CONFLICT | UNPROVEN | GAP |
| --- | --- | --- | --- | --- | --- |
| 3 | SUPPORT | 29 | 3 | 16 | 0 |
| 3 | CONFLICT | 16 | 0 | 16 | 0 |
| 3 | UNPROVEN | 2 | 3 | 59 | 0 |
| 4 | SUPPORT | 29 | 3 | 16 | 0 |
| 4 | CONFLICT | 16 | 0 | 16 | 0 |
| 4 | UNPROVEN | 2 | 3 | 59 | 0 |

## Cost of Conservatism on Clean Stores

| Seed | Condition | Primary exact | Primary GAP | Primary calls | Control calls |
| --- | --- | --- | --- | --- | --- |
| 3 | intact | 35/72 | 37/72 | 50 | 75 |
| 4 | intact | 35/72 | 37/72 | 49 | 74 |

## Costs by Condition

| Seed | Condition | Trials | Primary match | Primary non-GAP / GAP | Primary calls (h/m) | Control wrong non-GAP | Control GAP | Control calls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | intact | 72 | 72 | 35 / 37 | 50 (35/15) | 0 | 0 | 75 |
| 3 | flip_first | 72 | 72 | 28 / 44 | 48 (33/15) | 26 | 0 | 68 |
| 3 | flip_second | 72 | 72 | 27 / 45 | 45 (30/15) | 30 | 0 | 73 |
| 4 | intact | 72 | 72 | 35 / 37 | 49 (33/16) | 0 | 0 | 74 |
| 4 | flip_first | 72 | 72 | 27 / 45 | 45 (29/16) | 27 | 0 | 69 |
| 4 | flip_second | 72 | 72 | 28 / 44 | 46 (30/16) | 29 | 0 | 70 |

## Path Predictions for Hypothetical Completions

Each question and goal uses one set of eight completion predictions shared across both planners and all three store conditions, billed per arm and condition.

| Seed | Executed once | Primary total | Control total |
| --- | --- | --- | --- |
| 3 | 2254 | 6762 | 6762 |
| 4 | 2265 | 6795 | 6795 |

## Gate Checks

| Check | Seed 3 | Seed 4 |
| --- | --- | --- |
| `primary_matches_attainable_216` | True | True |
| `primary_zero_wrong_non_gap` | True | True |
| `primary_flip_non_gap_ge_36` | True | True |
| `primary_fewer_calls_than_scan_all` | True | True |
| `control_makes_false_support_or_missed_conflict_on_flips` | True | True |
| `perfect_atomic_reads` | True | True |
| `j63_cut_integrity` | True | True |
| `stable_6_of_6` | True | True |
| `finite_and_zero_ties` | True | True |
| `all_576_hypotheses_match_oracle` | True | True |
| `leakage_passed` | True | True |

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.flipped_store --data-root .data --checkpoint-root .checkpoints
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_flipped_store.py tests/test_partial_store.py
```

## Scope and Limitations

- Fixed synthetic two-route simple-cycle topology with explicit two-gap prior.
- Trusted absence and at most one reversed cross link in the exact-pair store.
- Hand-written exhaustive planner over 24 worlds (no learning or tuning).
- Reused J08 checkpoints (seeds 3 and 4); no general safety or speedup claim.
