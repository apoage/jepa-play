# J135 Auto-Choice Diagnostic

- **Passed:** `False`
- **Threshold (LOO max error gap):** `0.00000000`
- **Local LOO:** 120/120 correct, 0 wrong, 0 tied, 0 missing, 0 ambiguous
- **Distinct exemplars:** 30 / 46 callbacks (16 repeated)
- **Local/external overlap:** 0

With no local leave-one-out errors, the threshold defaulted to zero. Only winners outside the menu triggered deferral. Six wrong choices rule out automatic deployment on this fixture.

## Results (46 J133 callbacks)

| Policy | Automatic | Deferred | Correct | Wrong | Recoveries covered |
|---|---:|---:|---:|---:|---:|
| Primary (gated 3-centroid) | 40 | 6 | 34 | 6 | 22/24 |
| Control: always_first | 46 | 0 | 27 | 19 | 5/24 |
| Control: ungated_best_of_two | 46 | 0 | 36 | 10 | 22/24 |

## Gates

- `automatic_ge_23`: `True`
- `recoveries_covered_ge_12`: `True`
- `zero_wrong_choices`: `False`
- `exact_reversed_spelling_parity`: `True`
- `no_local_external_exemplar_overlap`: `True`

## Limitations

- Development fixture (J133 logged prompts, no live teacher execution).
- Fixed topology (J91 seeds 23/25/31, 3 local latent states).
- Cached static token vectors (J97 glimmer-tokens).
- Cooperative menu reference used for scoring only after predictions frozen.
