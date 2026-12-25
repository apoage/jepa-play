# J178 · Can correcting predicted states improve time selection?

**Both runs missed the primary gate.** With feedback, the predictor selected the right time on all 768 late queries in each run. But on seed 179 even a perfect result could recover only 11 and 12 errors respectively. The required five percentage points meant recovering at least 13 of 256 on every seed.

| Late correct out of 256 | First free | First score only | First feedback | Repeat free | Repeat score only | Repeat feedback |
|---|---:|---:|---:|---:|---:|---:|
| 178 | 238 | 256 | 256 | 238 | 256 | 256 |
| 179 | 245 | 256 | 256 | 244 | 256 | 256 |
| 180 | 237 | 254 | 256 | 238 | 255 | 256 |
| **Total out of 768** | **720** | **766** | **768** | **720** | **767** | **768** |

Both controls preserved states exactly across all eight steps in each run. Both fits per world recovered rank four from training observations. Free, score-only and feedback each got 768/768 early queries right in both runs. In the repeat, step-eight MSE fell from 0.008821 to 0.000148 with feedback and mean Kendall tau-b rose from 0.9613 to 0.9789.

Feedback added only 0.26 and 0.13 percentage points over score-only. The secondary test required two points in both passing runs. These results leave too little headroom to establish whether recurrent correction helps time selection over scoring alone. The repeat retrained on the same seeds and queries, so the two runs do not double the sample size.

[First run](stable-span.json) · [Independent retraining](stable-span-repeat.json). Both files include all curves, paired comparisons and gates. The detailed tables below describe the first run.

## First run


**Overall gate (single run):** FAIL

## Protocol & Scope
- Fresh seeds `178, 179, 180`; J171 trainer unchanged (`16704` trainable predictor params, `4096` pairs, batch `128`, Adam `0.001`, `2000` steps).
- Uncentered float64 SVD fitted **solely** on the 4096 training `z0` observations; keeps smallest rank accounting for `>= 99.99%` squared singular values. No rank hint, no Q, no targets, no goals, no test data.
- Same frozen predictor object per seed for all arms; `z0` only at rollout; no true Q at prediction.
- J177 precision protocol: native float64 bases, `HIGHEST` double projection dots inside local `jax.enable_x64()`, cast back to `float32` before feedback, predictor in `float32`.
- Full-rank controls: `eye` (float64 identity) and `dense_rand` (native float64 QR of Gaussian `seed*1000+7`). Gate on worse max delta `<= 1e-4`.
- Random rank-matched control uses QR of independent Gaussian `(seed*1000+6)` with feedback.
- No claim of general reasoning, action planning, or layer attribution.
- Config: seeds `[178, 179, 180]`, state `64`, horizon `8`, energy threshold `0.9999`, identity tol `0.0001`.

## Per-Seed Results

| Seed | Rank | Energy | Eye delta | Dense QR delta | Arm | Exact 1..4 | Exact 5..8 | Exact all | Ties | Step-8 MSE | Mean tau-b |
|---:|---:|---:|---:|---:|:---|---:|---:|---:|---:|---:|---:|
| 178 | 4 | 1.000000 | 0.00e+00 | 0.00e+00 | free | 256/256 (100.0%) | 238/256 (93.0%) | 494/512 (96.5%) | 0 | 0.008460 | 0.9661 |
| 178 | 4 | 1.000000 | 0.00e+00 | 0.00e+00 | score_obs | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 0 | 0.000728 | 0.9741 |
| 178 | 4 | 1.000000 | 0.00e+00 | 0.00e+00 | proj_obs | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 0 | 0.000175 | 0.9778 |
| 178 | 4 | 1.000000 | 0.00e+00 | 0.00e+00 | proj_rand | 76/256 (29.7%) | 13/256 (5.1%) | 89/512 (17.4%) | 0 | 0.038792 | 0.0801 |
| 178 | 4 | 1.000000 | 0.00e+00 | 0.00e+00 | oracle | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 0 | 0.000000 | 1.0000 |
| 179 | 4 | 1.000000 | 0.00e+00 | 0.00e+00 | free | 256/256 (100.0%) | 245/256 (95.7%) | 501/512 (97.9%) | 0 | 0.007133 | 0.9661 |
| 179 | 4 | 1.000000 | 0.00e+00 | 0.00e+00 | score_obs | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 0 | 0.000777 | 0.9690 |
| 179 | 4 | 1.000000 | 0.00e+00 | 0.00e+00 | proj_obs | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 0 | 0.000166 | 0.9781 |
| 179 | 4 | 1.000000 | 0.00e+00 | 0.00e+00 | proj_rand | 87/256 (34.0%) | 0/256 (0.0%) | 87/512 (17.0%) | 0 | 0.120957 | 0.0312 |
| 179 | 4 | 1.000000 | 0.00e+00 | 0.00e+00 | oracle | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 0 | 0.000000 | 1.0000 |
| 180 | 4 | 1.000000 | 0.00e+00 | 0.00e+00 | free | 256/256 (100.0%) | 237/256 (92.6%) | 493/512 (96.3%) | 0 | 0.010851 | 0.9521 |
| 180 | 4 | 1.000000 | 0.00e+00 | 0.00e+00 | score_obs | 256/256 (100.0%) | 254/256 (99.2%) | 510/512 (99.6%) | 0 | 0.001979 | 0.9662 |
| 180 | 4 | 1.000000 | 0.00e+00 | 0.00e+00 | proj_obs | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 0 | 0.000103 | 0.9801 |
| 180 | 4 | 1.000000 | 0.00e+00 | 0.00e+00 | proj_rand | 64/256 (25.0%) | 16/256 (6.2%) | 80/512 (15.6%) | 0 | 0.078189 | 0.1215 |
| 180 | 4 | 1.000000 | 0.00e+00 | 0.00e+00 | oracle | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 0 | 0.000000 | 1.0000 |

## Pooled Results (3 seeds, 1536 queries)

| Arm | Exact 1..4 | Exact 5..8 | Exact all | Step-8 MSE | Mean tau-b |
|:---|---:|---:|---:|---:|---:|
| free | 768/768 (100.0%) | 720/768 (93.8%) | 1488/1536 (96.9%) | 0.008815 | 0.9614 |
| score_obs | 768/768 (100.0%) | 766/768 (99.7%) | 1534/1536 (99.9%) | 0.001161 | 0.9698 |
| proj_obs | 768/768 (100.0%) | 768/768 (100.0%) | 1536/1536 (100.0%) | 0.000148 | 0.9787 |
| proj_rand | 227/768 (29.6%) | 29/768 (3.8%) | 256/1536 (16.7%) | 0.079313 | 0.0776 |
| oracle | 768/768 (100.0%) | 768/768 (100.0%) | 1536/1536 (100.0%) | 0.000000 | 1.0000 |

## Pooled Rollout MSE by Time Step

| Arm | t=1 | t=2 | t=3 | t=4 | t=5 | t=6 | t=7 | t=8 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| free | 0.000011 | 0.000034 | 0.000071 | 0.000147 | 0.000343 | 0.000934 | 0.002815 | 0.008815 |
| score_obs | 0.000010 | 0.000028 | 0.000049 | 0.000078 | 0.000118 | 0.000199 | 0.000430 | 0.001161 |
| proj_obs | 0.000010 | 0.000027 | 0.000046 | 0.000067 | 0.000088 | 0.000107 | 0.000126 | 0.000148 |
| proj_rand | 0.028988 | 0.031945 | 0.037524 | 0.044479 | 0.051993 | 0.059843 | 0.068654 | 0.079313 |

## Paired Wins / Losses (Pooled)

| Comparison | All (W/L) | t=1..4 (W/L) | t=5..8 (W/L) |
|:---|:---:|:---:|:---:|
| proj_obs_vs_free | 48/0 | 0/0 | 48/0 |
| proj_obs_vs_score_obs | 2/0 | 0/0 | 2/0 |
| proj_obs_vs_proj_rand | 1280/0 | 541/0 | 739/0 |
| score_obs_vs_free | 48/2 | 0/0 | 48/2 |

## Gate Summary
- Distinct fits across seeds: `True`
- All seeds passed: `False`
- Pooled step-8 MSE `proj_obs <= 0.5 * free`: `True` (`0.000148` vs `0.008815`)
- Pooled mean Kendall tau-b `proj_obs > free`: `True` (`0.9787` vs `0.9614`)
- Feedback vs score-only pooled late gain: `+0.26pp` (NOT met in this run (insufficient evidence for feedback > score_obs))

- Seed 178: PASS (rank=4, cov=True, oracle=True, id=True, early>=95=True, late>=95=True, +5pp_free=True, +15pp_rand=True)
- Seed 179: FAIL (rank=4, cov=True, oracle=True, id=True, early>=95=True, late>=95=True, +5pp_free=False, +15pp_rand=True)
- Seed 180: PASS (rank=4, cov=True, oracle=True, id=True, early>=95=True, late>=95=True, +5pp_free=True, +15pp_rand=True)
