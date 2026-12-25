# J171: Latent-Time Goal Prediction with Shared `Core.think`

**Overall gate:** FAIL

## Protocol & Scope
- Offline synthetic prerequisite for planning; no retrieval, teacher, or external memory.
- Goal is constructed as exact future observation `z` at sampled arrival time `t in 1..8`; time is selected by minimizing squared distance over `t=1..8` (exact ties counted wrong).
- No claim of action planning or general reasoning.
- Trainable leaves: `step_norm`, `step_up`, `step_down` only (`16704` parameters); all other `Core` leaves frozen outside optimizer.
- Config: seeds `[171, 172, 173]`, state `64`, train starts `4096`, steps `2000`, batch `128`, Adam LR `0.001`, ridge alpha `0.0001`, test queries `512` (`64` per time `1..8`).

## Per-Seed Results

| Seed | Leakage | Method | 1-step MSE | Exact 1..4 | Exact 5..8 | Exact all | Ties |
|---:|:---:|:---|---:|---:|---:|---:|---:|
| 171 | PASS | core | 0.000012 | 256/256 (100.0%) | 227/256 (88.7%) | 483/512 (94.3%) | 0 |
| 171 | PASS | linear_extrap | 0.000012 | 135/256 (52.7%) | 0/256 (0.0%) | 135/512 (26.4%) | 0 |
| 171 | PASS | affine_ridge | 0.001634 | 143/256 (55.9%) | 91/256 (35.5%) | 234/512 (45.7%) | 0 |
| 171 | PASS | oracle | 0.000000 | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 0 |
| 172 | PASS | core | 0.000010 | 256/256 (100.0%) | 235/256 (91.8%) | 491/512 (95.9%) | 0 |
| 172 | PASS | linear_extrap | 0.000010 | 145/256 (56.6%) | 0/256 (0.0%) | 145/512 (28.3%) | 0 |
| 172 | PASS | affine_ridge | 0.001607 | 154/256 (60.2%) | 98/256 (38.3%) | 252/512 (49.2%) | 0 |
| 172 | PASS | oracle | 0.000000 | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 0 |
| 173 | PASS | core | 0.000012 | 256/256 (100.0%) | 237/256 (92.6%) | 493/512 (96.3%) | 0 |
| 173 | PASS | linear_extrap | 0.000012 | 137/256 (53.5%) | 0/256 (0.0%) | 137/512 (26.8%) | 0 |
| 173 | PASS | affine_ridge | 0.001692 | 141/256 (55.1%) | 104/256 (40.6%) | 245/512 (47.9%) | 0 |
| 173 | PASS | oracle | 0.000000 | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 0 |

## Pooled Results (3 seeds, 1536 queries)

| Method | 1-step MSE | Exact 1..4 | Exact 5..8 | Exact all |
|:---|---:|---:|---:|---:|
| core | 0.000011 | 768/768 (100.0%) | 699/768 (91.0%) | 1467/1536 (95.5%) |
| linear_extrap | 0.000011 | 417/768 (54.3%) | 0/768 (0.0%) | 417/1536 (27.1%) |
| affine_ridge | 0.001644 | 438/768 (57.0%) | 293/768 (38.2%) | 731/1536 (47.6%) |
| oracle | 0.000000 | 768/768 (100.0%) | 768/768 (100.0%) | 1536/1536 (100.0%) |

## Pooled Rollout MSE by Time Step

| Method | t=1 | t=2 | t=3 | t=4 | t=5 | t=6 | t=7 | t=8 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| core | 0.000011 | 0.000035 | 0.000071 | 0.000151 | 0.000365 | 0.001026 | 0.003161 | 0.009987 |
| linear_extrap | 0.000011 | 0.006496 | 0.046338 | 0.137078 | 0.268970 | 0.424995 | 0.600274 | 0.792782 |
| affine_ridge | 0.001644 | 0.005750 | 0.010682 | 0.014992 | 0.017793 | 0.018917 | 0.018837 | 0.018139 |

## Paired Wins / Losses (Pooled)

| Comparison | All (W/L) | t=1..4 (W/L) | t=5..8 (W/L) |
|:---|:---:|:---:|:---:|
| core_vs_linear_extrap | 1050/0 | 351/0 | 699/0 |
| core_vs_affine_ridge | 781/45 | 330/0 | 451/45 |

## Seed Gates
- Seed 171: FAIL (leak=True, oracle=True, 1..4=True, 5..8=False, >lin+15pp=True, >ridge+15pp=True)
- Seed 172: PASS (leak=True, oracle=True, 1..4=True, 5..8=True, >lin+15pp=True, >ridge+15pp=True)
- Seed 173: PASS (leak=True, oracle=True, 1..4=True, 5..8=True, >lin+15pp=True, >ridge+15pp=True)
