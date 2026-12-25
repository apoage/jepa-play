# J137 Neighbor-Vote Selective Choice

- **Passed:** `False`
- **Local pool:** 120/120 valid distinct (complete=True)
- **Distinct exemplars:** 30 / 46 callbacks (16 repeated)
- **Distinct exemplar safety (primary):** 11 chosen w/o wrong, 19 all deferred, 0 with any wrong
- **Local/external overlap:** 0

## Results (46 J133 callbacks)

| Policy | Automatic | Deferred | Correct | Wrong | Recoveries covered |
|---|---:|---:|---:|---:|---:|
| Primary (`neighbor_vote`) | 13 | 33 | 13 | 0 | 11/24 |
| Control (`centroid_only`) | 40 | 6 | 34 | 6 | 22/24 |
| Control (`neighbors_only`) | 13 | 33 | 13 | 0 | 11/24 |

## Primary status breakdown

- `chosen`: 13
- `disagreement`: 33

## Gates

- `automatic_ge_23`: `False`
- `recoveries_covered_ge_12`: `False`
- `zero_wrong_choices`: `True`
- `exact_reversed_spelling_parity`: `True`
- `no_local_external_exemplar_overlap`: `True`

## Limitations

- Fixed development fixture (46 J133 prompts from J135, shuffle 96).
- Cached J97 static vectors are shared by both centroid scores and nearest-neighbor lookup.
- Repeated exemplars exist (30 distinct exemplars across 46 callbacks).
- No live teacher execution, no new holdout, no generalization claim.
