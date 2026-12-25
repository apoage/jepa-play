# J175: Training-Only Observed-Span Projection

**Overall gate:** FAIL

## Replication and failed control

Both the original run and the single independent rerun failed. The complete JSON
matched byte for byte, including predictor fingerprints. The two executions share
the same seeds and must not be counted as six independent fits. The shared
[replay file](observed-span.json) has SHA-256 `2bada59e9a6d44c3f40473788b67957e260300c845b6c1564a85fe1b46718ccd`.

| Seed | Original free late | Repeat free late | Original feedback late | Repeat feedback late | Identity delta in both |
|---|---:|---:|---:|---:|---:|
| 174 | 227/256 | 227/256 | 256/256 | 256/256 | 0.0199159384 |
| 175 | 237/256 | 237/256 | 256/256 | 256/256 | 0.0163756609 |
| 176 | 206/256 | 206/256 | 256/256 | 256/256 | 0.0213989317 |

The full-rank identity path should preserve the unmodified trajectory within
0.0001. All three seeds exceeded that tolerance. The apparent gains below
remain unverified because changing the execution path alone changed states.
The measurements do not identify the numerical cause. A separate precision
diagnostic is needed before attributing the result to projection.

## Protocol & Scope
- Fresh seeds `174, 175, 176`; J171 trainer unchanged (`16704` trainable predictor params, `4096` pairs, batch `128`, Adam `0.001`, `2000` steps).
- Uncentered float64 SVD fitted **solely** on the 4096 training `z0` observations; keeps smallest rank accounting for `>= 99.99%` squared singular values. No rank hint, no Q, no targets, no goals, no test data.
- Same frozen predictor object per seed for all arms; `z0` only at rollout; no true Q at prediction.
- Random control uses QR of independent Gaussian `(seed*1000+6)` with the same fitted rank.
- No claim of general reasoning, action planning, or layer attribution.
- Config: seeds `[174, 175, 176]`, state `64`, horizon `8`, energy threshold `0.9999`.

## Per-Seed Results

| Seed | Rank | Energy | ID delta | Arm | Exact 1..4 | Exact 5..8 | Exact all | Ties | Step-8 MSE | Mean tau-b |
|---:|---:|---:|---:|:---|---:|---:|---:|---:|---:|---:|
| 174 | 4 | 1.000000 | 1.99e-02 | free | 256/256 (100.0%) | 227/256 (88.7%) | 483/512 (94.3%) | 0 | 0.016172 | 0.9475 |
| 174 | 4 | 1.000000 | 1.99e-02 | score_obs | 256/256 (100.0%) | 252/256 (98.4%) | 508/512 (99.2%) | 0 | 0.002528 | 0.9601 |
| 174 | 4 | 1.000000 | 1.99e-02 | proj_obs | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 0 | 0.000102 | 0.9771 |
| 174 | 4 | 1.000000 | 1.99e-02 | proj_rand | 68/256 (26.6%) | 0/256 (0.0%) | 68/512 (13.3%) | 0 | 0.091742 | 0.0244 |
| 174 | 4 | 1.000000 | 1.99e-02 | oracle | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 0 | 0.000000 | 1.0000 |
| 175 | 4 | 1.000000 | 1.64e-02 | free | 256/256 (100.0%) | 237/256 (92.6%) | 493/512 (96.3%) | 0 | 0.009258 | 0.9630 |
| 175 | 4 | 1.000000 | 1.64e-02 | score_obs | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 0 | 0.001341 | 0.9653 |
| 175 | 4 | 1.000000 | 1.64e-02 | proj_obs | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 0 | 0.000132 | 0.9788 |
| 175 | 4 | 1.000000 | 1.64e-02 | proj_rand | 79/256 (30.9%) | 2/256 (0.8%) | 81/512 (15.8%) | 0 | 0.063383 | 0.0589 |
| 175 | 4 | 1.000000 | 1.64e-02 | oracle | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 0 | 0.000000 | 1.0000 |
| 176 | 4 | 1.000000 | 2.14e-02 | free | 256/256 (100.0%) | 206/256 (80.5%) | 462/512 (90.2%) | 0 | 0.024007 | 0.9222 |
| 176 | 4 | 1.000000 | 2.14e-02 | score_obs | 256/256 (100.0%) | 255/256 (99.6%) | 511/512 (99.8%) | 0 | 0.001759 | 0.9654 |
| 176 | 4 | 1.000000 | 2.14e-02 | proj_obs | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 0 | 0.000097 | 0.9827 |
| 176 | 4 | 1.000000 | 2.14e-02 | proj_rand | 75/256 (29.3%) | 3/256 (1.2%) | 78/512 (15.2%) | 0 | 0.090965 | 0.0271 |
| 176 | 4 | 1.000000 | 2.14e-02 | oracle | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 0 | 0.000000 | 1.0000 |

## Pooled Results (3 seeds, 1536 queries)

| Arm | Exact 1..4 | Exact 5..8 | Exact all | Step-8 MSE | Mean tau-b |
|:---|---:|---:|---:|---:|---:|
| free | 768/768 (100.0%) | 670/768 (87.2%) | 1438/1536 (93.6%) | 0.016479 | 0.9442 |
| score_obs | 768/768 (100.0%) | 763/768 (99.3%) | 1531/1536 (99.7%) | 0.001876 | 0.9636 |
| proj_obs | 768/768 (100.0%) | 768/768 (100.0%) | 1536/1536 (100.0%) | 0.000110 | 0.9795 |
| proj_rand | 222/768 (28.9%) | 5/768 (0.7%) | 227/1536 (14.8%) | 0.082030 | 0.0368 |
| oracle | 768/768 (100.0%) | 768/768 (100.0%) | 1536/1536 (100.0%) | 0.000000 | 1.0000 |

## Pooled Rollout MSE by Time Step

| Arm | t=1 | t=2 | t=3 | t=4 | t=5 | t=6 | t=7 | t=8 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| free | 0.000012 | 0.000036 | 0.000077 | 0.000181 | 0.000498 | 0.001578 | 0.005237 | 0.016479 |
| score_obs | 0.000010 | 0.000026 | 0.000044 | 0.000070 | 0.000117 | 0.000243 | 0.000645 | 0.001876 |
| proj_obs | 0.000009 | 0.000026 | 0.000041 | 0.000057 | 0.000073 | 0.000087 | 0.000098 | 0.000110 |
| proj_rand | 0.028656 | 0.031285 | 0.036726 | 0.044091 | 0.052493 | 0.061543 | 0.071289 | 0.082030 |

## Paired Wins / Losses (Pooled)

| Comparison | All (W/L) | t=1..4 (W/L) | t=5..8 (W/L) |
|:---|:---:|:---:|:---:|
| proj_obs_vs_free | 98/0 | 0/0 | 98/0 |
| proj_obs_vs_score_obs | 5/0 | 0/0 | 5/0 |
| proj_obs_vs_proj_rand | 1309/0 | 546/0 | 763/0 |
| score_obs_vs_free | 97/4 | 0/0 | 97/4 |

## Gate Summary
- Distinct fits across seeds: `True`
- All seeds passed: `False`
- Pooled step-8 MSE `proj_obs <= 0.5 * free`: `True` (`0.000110` vs `0.016479`)
- Pooled mean Kendall tau-b `proj_obs > free`: `True` (`0.9795` vs `0.9442`)

- Seed 174: FAIL (rank=4, cov=True, oracle=True, id=False, early>=95=True, late>=95=True, +5pp_free=True, +15pp_rand=True)
- Seed 175: FAIL (rank=4, cov=True, oracle=True, id=False, early>=95=True, late>=95=True, +5pp_free=True, +15pp_rand=True)
- Seed 176: FAIL (rank=4, cov=True, oracle=True, id=False, early>=95=True, late>=95=True, +5pp_free=True, +15pp_rand=True)
