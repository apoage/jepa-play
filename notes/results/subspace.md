# J174: Separate Distance Penalties from Recurrent Drift

**Verdict — inconclusive.** The required independent reproduction of J171 failed.
The curves and tables below preserve the original worker run only. Its within-run
effects cannot be accepted as a verified result.

## Verification record

Each column counts correct baseline timing choices out of 512. Passing also requires
the same individual decisions as J171.

| Run | Seed 171 | Seed 172 | Seed 173 | Parity |
|---|---:|---:|---:|---|
| J171 reference | 483 | 491 | 493 | Reference |
| Original J174 worker | 483 | 491 | 493 | Yes |
| Lead, restricted CPU affinity | 482 | 490 | 493 | No |
| Lead, original command | 482 | 490 | 493 | No |
| Standalone J171 rerun | 483 | 491 | 493 | Yes |
| Shared trainer, first run | 483 | 491 | 493 | Yes |
| Shared trainer, second run | 482 | 490 | 493 | No |

The standalone J171 rerun matched its saved JSON byte for byte. After the first
two verification failures we replaced the duplicate training loop with a call
to J171's trainer and required two consecutive matching runs. We stopped at
the second run's failure. The reason for the variation is unknown. A one-count
difference in accuracy need not mean only one decision changed.

The [archive](subspace.json) pairs the original curves with the final failed
parity checks under `audit`. New runs write to `.data/j174/` and exit with
status 1 on a parity failure. Failed runs contribute no intervention scores.
Future experiments should pair all comparisons within each frozen fit and
report variation across fits.

## Original worker run only

**Parity:** PASS | **Orthogonal decomposition:** PASS | **Scoring effect:** YES | **Feedback effect:** YES

## Scope & Caveats
- Privileged diagnostic on reused J171 synthetic worlds (seeds 171..173, fixed simulator basis `Q`).
- No architecture changes, tuning, retrieval, teacher, or external memory.
- No claim of general reasoning, layer attribution, or deployable method.

## Per-Seed Results

| Seed | Arm | Exact 1..4 | Exact 5..8 | Exact all | Ties | Step-8 MSE | Mean tau-b |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 171 | free_64d | 256/256 (100.0%) | 227/256 (88.7%) | 483/512 (94.3%) | 0 | 0.010856 | 0.9509 |
| 171 | score_4d | 256/256 (100.0%) | 253/256 (98.8%) | 509/512 (99.4%) | 0 | 0.001191 | 0.9643 |
| 171 | proj_4d_step | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 0 | 0.000161 | 0.9781 |
| 171 | oracle | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 0 | 0.000000 | 1.0000 |
| 172 | free_64d | 256/256 (100.0%) | 235/256 (91.8%) | 491/512 (95.9%) | 0 | 0.008941 | 0.9591 |
| 172 | score_4d | 256/256 (100.0%) | 255/256 (99.6%) | 511/512 (99.8%) | 0 | 0.001206 | 0.9661 |
| 172 | proj_4d_step | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 0 | 0.000093 | 0.9774 |
| 172 | oracle | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 0 | 0.000000 | 1.0000 |
| 173 | free_64d | 256/256 (100.0%) | 237/256 (92.6%) | 493/512 (96.3%) | 0 | 0.010164 | 0.9636 |
| 173 | score_4d | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 0 | 0.001212 | 0.9689 |
| 173 | proj_4d_step | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 0 | 0.000134 | 0.9767 |
| 173 | oracle | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 0 | 0.000000 | 1.0000 |

## Pooled Results (3 seeds, 1536 queries)

| Arm | Exact 1..4 | Exact 5..8 | Exact all | Step-8 MSE | Mean tau-b |
|:---|---:|---:|---:|---:|---:|
| free_64d | 768/768 (100.0%) | 699/768 (91.0%) | 1467/1536 (95.5%) | 0.009987 | 0.9579 |
| score_4d | 768/768 (100.0%) | 764/768 (99.5%) | 1532/1536 (99.7%) | 0.001203 | 0.9664 |
| proj_4d_step | 768/768 (100.0%) | 768/768 (100.0%) | 1536/1536 (100.0%) | 0.000129 | 0.9774 |
| oracle | 768/768 (100.0%) | 768/768 (100.0%) | 1536/1536 (100.0%) | 0.000000 | 1.0000 |

## Pooled Per-Step MSE & Free Outside-Subspace Share

| Metric | t=1 | t=2 | t=3 | t=4 | t=5 | t=6 | t=7 | t=8 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| free_64d | 0.000011 | 0.000035 | 0.000071 | 0.000151 | 0.000365 | 0.001026 | 0.003161 | 0.009987 |
| score_4d | 0.000009 | 0.000028 | 0.000047 | 0.000074 | 0.000121 | 0.000215 | 0.000458 | 0.001203 |
| proj_4d_step | 0.000009 | 0.000027 | 0.000045 | 0.000065 | 0.000083 | 0.000097 | 0.000111 | 0.000129 |
| free_outside_mse | 0.000002 | 0.000007 | 0.000024 | 0.000076 | 0.000245 | 0.000811 | 0.002702 | 0.008784 |
| free_outside_share | 16.6% | 21.3% | 33.9% | 50.6% | 67.0% | 79.1% | 85.5% | 88.0% |

## Paired Wins / Losses (Pooled)

| Comparison | All (W/L) | t=1..4 (W/L) | t=5..8 (W/L) |
|:---|:---:|:---:|:---:|
| score_4d_vs_free_64d | 68/3 | 0/0 | 68/3 |
| proj_4d_step_vs_free_64d | 69/0 | 0/0 | 69/0 |
| proj_4d_step_vs_score_4d | 4/0 | 0/0 | 4/0 |

## Gate Evaluation
- Scoring effect: `YES` (score_4d pooled late `764/768 >= 734`, seed 171 late `253/256 >= 231`, free outside share at t=8 `87.95% > 50%`).
- Feedback effect: `YES` (score_4d late errors `4` -> proj_4d_step `0`, step-8 MSE `0.001203` -> `0.000129`).
