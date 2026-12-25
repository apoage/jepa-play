# J136 Local Margins Diagnostic

- **Passed:** `False`
- **Per-state cutoffs (4th smallest LOO gap of 40):** state `0` = `0.09030890`, state `1` = `0.07764625`, state `2` = `0.05186066`
- **Distinct exemplars:** 30 / 46 callbacks (16 repeated)
- **Distinct exemplar safety (primary):** 9 chosen, 9 all-correct, 0 any-wrong, 21 deferred-only
- **Reversal spelling parity:** 46/46
- **Local/external overlap:** 0

## Results (46 J133 callbacks)

| Policy | Automatic | Deferred | Correct | Wrong | Recoveries covered |
|---|---:|---:|---:|---:|---:|
| Primary (per-state 10th pct gap) | 13 | 33 | 13 | 0 | 7/24 |
| Control: J135 zero threshold | 40 | 6 | 34 | 6 | 22/24 |

## Per-State Counts (Primary)

| State | Cutoff | Automatic | Deferred | Correct | Wrong |
|---|---:|---:|---:|---:|---:|
| 0 | 0.09030890 | 3 | 16 | 3 | 0 |
| 1 | 0.07764625 | 2 | 11 | 2 | 0 |
| 2 | 0.05186066 | 8 | 6 | 8 | 0 |

## Post-Hoc Oracle Diagnostic (NOT used in primary policy)

- **Minimum strict global cutoff for zero wrong:** `0.02348905`
- **Max zero-wrong automatic coverage:** 23/46
- **Max zero-wrong recoveries covered:** 17/24
- **Correct choices tied at boundary (excluded):** 0
- **Both coverage targets (>=23/46 and >=12/24) possible:** `True`

## Gates

- `automatic_ge_23`: `False`
- `recoveries_covered_ge_12`: `False`
- `zero_wrong_choices`: `True`
- `exact_reversed_spelling_parity`: `True`
- `no_local_external_exemplar_overlap`: `True`

## Limitations

- Fixed development fixture (46 J133 logged callbacks, 30 distinct exemplars, 16 repeated).
- Cached 8-decimal rounded scores from J135 (J91 seeds 23/25/31, J133 shuffle 96).
- No live model execution, no training, and no generalization claims.
- Post-hoc oracle diagnostic is for analysis only and never fed back into the primary policy.
