# J182 · Training through four predictions

**Both runs passed the arrival-time test on all three seeds.** Feeding predictions back during training preserved early accuracy and eliminated late mistakes in this sample. At evaluation the predictor received just the starting state. A separate scorer compared its unaided rollout with an exact simulated goal.

| Training run | Early 1–4 | Late 5–8 | Extrapolation 9–12 |
|---|---:|---:|---:|
| One step, first fit | 768/768 | 680/768 | 88/1,536 |
| Four steps, first fit | 768/768 | 768/768 | 1,388/1,536 |
| One step, repeat | 768/768 | 679/768 | 90/1,536 |
| Four steps, repeat | 768/768 | 768/768 | 1,388/1,536 |

The [first fit](four-step.json) and [independent retraining](four-step-repeat.json) reuse the same data. The repeat baseline got 220, 221 and 238 of 256 late cases right on seeds 187–189. Four-step training got 256 on each. Both runs exceeded the required five percentage point gain on every seed, with at least 90% early and late accuracy and at most one percentage point early loss. Steps 9–12 are descriptive and use the same starting states with a second goal.

The baseline sees the true preceding state at each training step. The four-step model must use its own predictions after the first step. Both predict 128 transitions per update with the same 16,704 trainable parameters, batches and targets. This matches transition counts and updates. Wall time and memory use may differ. The final training losses measure different prediction tasks.

No inference-time projection was applied. Distances were rounded to eight decimals before scoring. The proposed seeds 174–176 had already been used in J175, so the brief reserved 187–189 before scoring. This experiment tests time selection in a synthetic world. It leaves action choice open. The detailed tables below describe the first fit.

## Protocol & Scope
- Fresh seeds `[187, 188, 189]`, J171 nonlinear world, state `64`, trainable predictor params `16704`.
- Training: `1024` independent sequences of steps `0..4` (`4096` adjacent transitions), `2000` Adam updates (`lr=0.001`), batch `32` sequences/step.
- Both arms initialized once from same weights and trained sequentially with identical batch sequence indices.
- Primary task: 512 test starts, balanced times `1..8` (64 each), nearest squared distance among steps `1..8` (ties wrong).
- Extrapolation task: same starts, balanced times `9..12` (128 each, RNG `seed*1000+9`), nearest among all 12 steps (descriptive only).
- The predictor runs without projection, teacher, retrieval or goals. No claim of planning or general reasoning.

## Per-Seed Results

| Seed | Split | Arm | Early (1..4) | Late (5..8) | Primary (1..8) | Extrap (9..12) | Ties (P/E) | Final MSE |
|---:|:---:|:---|---:|---:|---:|---:|---:|---:|
| 187 | PASS | baseline | 256/256 (100.0%) | 219/256 (85.5%) | 475/512 (92.8%) | 30/512 (5.9%) | 0/0 | 0.000012 |
| 187 | PASS | intervention | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 498/512 (97.3%) | 0/0 | 0.000057 |
| 187 | PASS | oracle | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 512/512 (100.0%) | 0/0 | - |
| 188 | PASS | baseline | 256/256 (100.0%) | 221/256 (86.3%) | 477/512 (93.2%) | 9/512 (1.8%) | 0/0 | 0.000011 |
| 188 | PASS | intervention | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 472/512 (92.2%) | 0/0 | 0.000056 |
| 188 | PASS | oracle | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 512/512 (100.0%) | 0/0 | - |
| 189 | PASS | baseline | 256/256 (100.0%) | 240/256 (93.8%) | 496/512 (96.9%) | 49/512 (9.6%) | 0/0 | 0.000010 |
| 189 | PASS | intervention | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 418/512 (81.6%) | 0/0 | 0.000088 |
| 189 | PASS | oracle | 256/256 (100.0%) | 256/256 (100.0%) | 512/512 (100.0%) | 512/512 (100.0%) | 0/0 | - |

## Pooled Results (3 seeds, 1536 queries)

| Arm | Early (1..4) | Late (5..8) | Primary (1..8) | Extrap (9..12) |
|:---|---:|---:|---:|---:|
| baseline | 768/768 (100.0%) | 680/768 (88.5%) | 1448/1536 (94.3%) | 88/1536 (5.7%) |
| intervention | 768/768 (100.0%) | 768/768 (100.0%) | 1536/1536 (100.0%) | 1388/1536 (90.4%) |
| oracle | 768/768 (100.0%) | 768/768 (100.0%) | 1536/1536 (100.0%) | 1536/1536 (100.0%) |

## Paired Wins / Losses (intervention vs baseline, Pooled)

| Range | Wins | Losses |
|:---|---:|---:|
| early | 0 | 0 |
| late | 88 | 0 |
| primary_all | 88 | 0 |
| extrap | 1301 | 1 |

## Pooled Per-Step MSE (t=1..12)

| Arm | t=1 | t=2 | t=3 | t=4 | t=5 | t=6 | t=7 | t=8 | t=9 | t=10 | t=11 | t=12 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.00001 | 0.00004 | 0.00008 | 0.00017 | 0.00047 | 0.00139 | 0.00434 | 0.01330 | 0.03756 | 0.09067 | 0.18322 | 0.31877 |
| intervention | 0.00002 | 0.00004 | 0.00006 | 0.00011 | 0.00019 | 0.00033 | 0.00057 | 0.00102 | 0.00184 | 0.00330 | 0.00580 | 0.01001 |

## Pooled Mean Latent Norm (t=1..12)

| Arm | t=1 | t=2 | t=3 | t=4 | t=5 | t=6 | t=7 | t=8 | t=9 | t=10 | t=11 | t=12 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 1.4139 | 1.4136 | 1.4138 | 1.4148 | 1.4200 | 1.4385 | 1.4954 | 1.6485 | 2.0000 | 2.6183 | 3.4630 | 4.4465 |
| intervention | 1.4146 | 1.4145 | 1.4142 | 1.4142 | 1.4159 | 1.4190 | 1.4231 | 1.4276 | 1.4349 | 1.4533 | 1.4903 | 1.5551 |
| oracle | 1.4142 | 1.4142 | 1.4142 | 1.4142 | 1.4142 | 1.4142 | 1.4142 | 1.4142 | 1.4142 | 1.4142 | 1.4142 | 1.4142 |

## Gate Summary
- Distinct fitted predictors across all seeds/arms: `True`
- All seeds passed: `True`
- Any baseline late ceiling (>95%): `False`

- Seed 187: PASS (split=True, oracle=True, init=True, distinct=True, early>=90=True, late>=90=True, late+5pp=True, early_loss<=1pp=True, ceiling=False)
- Seed 188: PASS (split=True, oracle=True, init=True, distinct=True, early>=90=True, late>=90=True, late+5pp=True, early_loss<=1pp=True, ceiling=False)
- Seed 189: PASS (split=True, oracle=True, init=True, distinct=True, early>=90=True, late>=90=True, late+5pp=True, early_loss<=1pp=True, ceiling=False)
