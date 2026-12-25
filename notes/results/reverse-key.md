# J39 Reverse-Key Retrieval Diagnostic

R5 diagnostic isolating backward retrieval through one known local suffix `W = U diag(s) V` when transpose (`W_fwd.T`) is no longer the inverse.
Magnitude of `y = x @ W + noise` is intentionally available during local operator fitting (outputs `y` are unnormalized).

## Config

- Seeds: `[53, 54, 55]`
- Dim: `12`, indexed external maps: `32`, demos/map: `96`
- Local demos: `96`, queries/condition: `128`, noise std: `0.01`, ridge: `0.001`
- Anisotropic singular values: `geomspace(0.25, 4.0, 12)`
- Orthogonal control singular values: `ones(12)`
- Pass gate per seed: aniso `reverse_ridge >= 120/128` AND `>= +12` over `forward_transpose`, ortho `reverse_ridge >= 120/128` AND `forward_transpose >= 120/128`, 0 collisions, 128 calls/arm/condition.
- Overall verdict: **PASS** (3/3 seeds)

## Per-Seed Results

| Seed | Condition | reverse_ridge | forward_transpose | forward_solve (diag) | rev - trans (gains/losses) | Calls/arm | Collisions |
|---:|---|---:|---:|---:|---:|---:|---:|
| 53 | anisotropic | 128/128 | 83/128 | 128/128 | +45 (+45/-0) | 128/128/128 | 0 |
| 53 | orthogonal | 128/128 | 128/128 | 128/128 | +0 (+0/-0) | 128/128/128 | 0 |
| 54 | anisotropic | 128/128 | 89/128 | 128/128 | +39 (+39/-0) | 128/128/128 | 0 |
| 54 | orthogonal | 128/128 | 128/128 | 128/128 | +0 (+0/-0) | 128/128/128 | 0 |
| 55 | anisotropic | 128/128 | 66/128 | 128/128 | +62 (+62/-0) | 128/128/128 | 0 |
| 55 | orthogonal | 128/128 | 128/128 | 128/128 | +0 (+0/-0) | 128/128/128 | 0 |

## Verdicts

| Seed | aniso_rev >= 120 | aniso_gain >= 12 | ortho_rev >= 120 | ortho_trans >= 120 | no_collisions | exact_calls | PASS |
|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 53 | True | True | True | True | True | True | **PASS** |
| 54 | True | True | True | True | True | True | **PASS** |
| 55 | True | True | True | True | True | True | **PASS** |

## Limitations

- Linear scan over 32 indexed external actions per query.
- Fixed, known single-step local suffix grammar (no discovery or autonomous planning).
- No abstention or calibration study; tie/miss counts as error.
- Assumes invertible `W` and unnormalized outputs exposing scale during local fitting.
