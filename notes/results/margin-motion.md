# J170: Margin Motion Diagnostic Ranking

**Verdict:** `FAIL` (offline fixed-budget diagnostic; reused J169/J167 dev set).

## Config
- Pool: J08 InfoNCE seeds `[0, 1, 2]`, `N = 9336`, steps `[1, 2, 3, 4]`.
- Budget: `floor(0.15 * 9336) = 1400` flagged per method.
- Risk: `sum(|m_{k+1} - m_k|), m_k = s_{k,0} - s_{k,1}` in `float64_from_saved_j169_scores`.
- Tie-break: `stable_sort_over_random_Random_170_shuffle` (`shuffle_seed=170`).

## Gates
- `coverage_complete`: `True`
- `parity_ok`: `True`
- `flag_ge_80pct_errors_pooled`: `False`
- `retain_ge_90pct_correct_each_seed`: `False`
- `beats_all_three_baselines_pooled`: `False`
- `passed`: `False`

## Pooled Summary (N=9336, K4 errors=1040)

| Method | Errors Flagged | Silent Errors | Correct Flagged | Correct Retained | Coverage | Accepted Acc | J169 Silent Caught |
|---|---:|---:|---:|---:|---:|---:|---:|
| `margin_motion` | 131 (12.60%) | 909 | 1269 | 7027 (84.70%) | 85.00% | 88.55% | 130/1039 |
| `low_abs_final_margin` | 162 (15.58%) | 878 | 1238 | 7058 (85.08%) | 85.00% | 88.94% | 161/1039 |
| `high_abs_final_margin` | 176 (16.92%) | 864 | 1224 | 7072 (85.25%) | 85.00% | 89.11% | 176/1039 |
| `shuffled` | 147 (14.13%) | 893 | 1253 | 7043 (84.90%) | 85.00% | 88.75% | 147/1039 |

## Pooled Slices: wording4 vs rest

### `wording4`
| Method | Errors Flagged | Silent Errors | Correct Flagged | Correct Retained | Coverage | Accepted Acc | J169 Silent Caught |
|---|---:|---:|---:|---:|---:|---:|---:|
| `margin_motion` | 127 (12.26%) | 909 | 1 | 3 (75.00%) | 87.69% | 0.33% | 127/1036 |
| `low_abs_final_margin` | 158 (15.25%) | 878 | 1 | 3 (75.00%) | 84.71% | 0.34% | 158/1036 |
| `high_abs_final_margin` | 176 (16.99%) | 860 | 0 | 4 (100.00%) | 83.08% | 0.46% | 176/1036 |
| `shuffled` | 146 (14.09%) | 890 | 1 | 3 (75.00%) | 85.87% | 0.34% | 146/1036 |

### `rest`
| Method | Errors Flagged | Silent Errors | Correct Flagged | Correct Retained | Coverage | Accepted Acc | J169 Silent Caught |
|---|---:|---:|---:|---:|---:|---:|---:|
| `margin_motion` | 4 (100.00%) | 0 | 1268 | 7024 (84.71%) | 84.67% | 100.00% | 3/3 |
| `low_abs_final_margin` | 4 (100.00%) | 0 | 1237 | 7055 (85.08%) | 85.04% | 100.00% | 3/3 |
| `high_abs_final_margin` | 0 (0.00%) | 4 | 1224 | 7068 (85.24%) | 85.25% | 99.94% | 0/3 |
| `shuffled` | 1 (25.00%) | 3 | 1252 | 7040 (84.90%) | 84.90% | 99.96% | 1/3 |

## Per-Seed Summary

### Seed 0
| Method | Errors Flagged | Silent Errors | Correct Flagged | Correct Retained | Coverage | Accepted Acc | J169 Silent Caught |
|---|---:|---:|---:|---:|---:|---:|---:|
| `margin_motion` | 88 (16.96%) | 431 | 379 | 2222 (85.43%) | 85.03% | 83.75% | 88/519 |
| `low_abs_final_margin` | 102 (19.65%) | 417 | 430 | 2171 (83.47%) | 82.95% | 83.89% | 102/519 |
| `high_abs_final_margin` | 92 (17.73%) | 427 | 477 | 2124 (81.66%) | 81.76% | 83.26% | 92/519 |
| `shuffled` | 71 (13.68%) | 448 | 386 | 2215 (85.16%) | 85.35% | 83.18% | 71/519 |

### Seed 1
| Method | Errors Flagged | Silent Errors | Correct Flagged | Correct Retained | Coverage | Accepted Acc | J169 Silent Caught |
|---|---:|---:|---:|---:|---:|---:|---:|
| `margin_motion` | 42 (8.08%) | 478 | 159 | 2441 (93.88%) | 93.56% | 83.62% | 41/519 |
| `low_abs_final_margin` | 59 (11.35%) | 461 | 274 | 2326 (89.46%) | 89.33% | 83.46% | 58/519 |
| `high_abs_final_margin` | 84 (16.15%) | 436 | 424 | 2176 (83.69%) | 83.72% | 83.31% | 84/519 |
| `shuffled` | 75 (14.42%) | 445 | 395 | 2205 (84.81%) | 84.94% | 83.21% | 75/519 |

### Seed 2
| Method | Errors Flagged | Silent Errors | Correct Flagged | Correct Retained | Coverage | Accepted Acc | J169 Silent Caught |
|---|---:|---:|---:|---:|---:|---:|---:|
| `margin_motion` | 1 (100.00%) | 0 | 731 | 2364 (76.38%) | 76.36% | 100.00% | 1/1 |
| `low_abs_final_margin` | 1 (100.00%) | 0 | 534 | 2561 (82.75%) | 82.72% | 100.00% | 1/1 |
| `high_abs_final_margin` | 0 (0.00%) | 1 | 323 | 2772 (89.56%) | 89.57% | 99.96% | 0/1 |
| `shuffled` | 1 (100.00%) | 0 | 472 | 2623 (84.75%) | 84.72% | 100.00% | 1/1 |

## Caveats
- Reused development set chosen after J169; offline fixed budget over the whole pool is not deployable calibration.
- Pooled scale risk: different seeds can have different cosine margin scales, so a single pooled rank/threshold can over-flag one seed and under-flag another.
