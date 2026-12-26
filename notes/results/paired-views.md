# J188 · Planning from paired observations with changing backgrounds

**Both runs missed the retention gate on seed 201.** The model using learned observations reached 476 goals there. The clean reference reached 510, so the required 95% retention meant at least 485. This is a ratio of success counts. Paired wins and losses appear below.

Increasing the standard deviation of the eight background channels from 2 to 8 and resampling them changed zero of 1,536 plan choices. The model using learned observations reached 1,470 goals in each condition. The clean model reached 1,507. The [first run](paired-views.json) and [independent repeat](paired-views-repeat.json) produced identical records on the same starts. Tables apply separately to each run.

The clean and learned predictors were fitted separately from the same initialization. Their inputs and training targets use different coordinate systems. This comparison cannot isolate information loss in the encoder from sensitivity to those coordinates during training. The noise comparison holds the fitted model fixed. It covers independent Gaussian backgrounds under fixed linear mixing and known dimensions. Language transfer remains open.

## Protocol & Disclosures
- First observation diagnostic toward roadmap 04, not the language gate.
- Fresh seeds `[199, 200, 201]`, J185 `gain` arm (`state=64`, `16832` trainable params).
- Observation: concatenate `z` (64) with 8 iid Gaussian nuisance channels (nominal std `2.0`, shifted std `8.0`), then fixed `72x72` orthogonal mixing matrix.
- Encoder: bottom `4` eigenvectors of uncentered paired-difference second moment restricted to top `12` eigenvectors of uncentered stacked training second moment. No labels, actions, goals, simulator `z`/`Q`, mix matrix, or test data in fitter. No centering or whitening.
- Explicitly disclosed: known dimensions (`data_span_dim=12`, `bottleneck_dim=4`), linear orthogonal mixing, and paired views with identical signal `z` and independent noise.
- Also fits top-4 PCA on the same stacked training observations as a descriptive representation control (no third predictor).
- No theorem, image understanding, or general reasoning claim.

## Per-Seed Ranks & View Distances

| Seed | Obs Rank | Diff Rank | Bottleneck Rank | Projected Rank | Learned Matched RMS | Learned Shuffled RMS | PCA Matched RMS | PCA Shuffled RMS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 199 | 12 | 8 | 4 | 4 | 0.000000 | 2.011188 | 5.728684 | 5.735487 |
| 200 | 12 | 8 | 4 | 4 | 0.000000 | 1.995157 | 5.720621 | 5.731464 |
| 201 | 12 | 8 | 4 | 4 | 0.000000 | 2.000753 | 5.750135 | 5.738629 |

## Per-Seed Planning Results

| Seed | Method | Success | Hidden Top-1 | Mean Rank | Ties | Final MSE |
|---:|:---|---:|---:|---:|---:|---:|
| 199 | clean | 497/512 (97.1%) | 474/512 (92.6%) | 1.102 | 0 | 0.000065 |
| 199 | learned_nominal | 510/512 (99.6%) | 487/512 (95.1%) | 1.049 | 0 | 0.000058 |
| 199 | learned_shifted | 510/512 (99.6%) | 487/512 (95.1%) | 1.049 | 0 | - |
| 199 | shifted_greedy | 126/512 (24.6%) | 116/512 (22.7%) | 3.635 | 0 | - |
| 199 | oracle | 512/512 (100.0%) | 512/512 (100.0%) | 1.000 | 0 | - |
| 200 | clean | 500/512 (97.7%) | 484/512 (94.5%) | 1.062 | 0 | 0.000075 |
| 200 | learned_nominal | 484/512 (94.5%) | 467/512 (91.2%) | 1.105 | 0 | 0.000096 |
| 200 | learned_shifted | 484/512 (94.5%) | 467/512 (91.2%) | 1.105 | 0 | - |
| 200 | shifted_greedy | 123/512 (24.0%) | 110/512 (21.5%) | 3.586 | 0 | - |
| 200 | oracle | 512/512 (100.0%) | 512/512 (100.0%) | 1.000 | 0 | - |
| 201 | clean | 510/512 (99.6%) | 483/512 (94.3%) | 1.057 | 0 | 0.000077 |
| 201 | learned_nominal | 476/512 (93.0%) | 445/512 (86.9%) | 1.164 | 0 | 0.000116 |
| 201 | learned_shifted | 476/512 (93.0%) | 445/512 (86.9%) | 1.164 | 0 | - |
| 201 | shifted_greedy | 131/512 (25.6%) | 112/512 (21.9%) | 3.461 | 0 | - |
| 201 | oracle | 512/512 (100.0%) | 512/512 (100.0%) | 1.000 | 0 | - |

## Pooled Results (3 seeds, 1536 queries)

| Method | Success | Hidden Top-1 | Mean Rank | Ties |
|:---|---:|---:|---:|---:|
| clean | 1507/1536 (98.1%) | 1441/1536 (93.8%) | 1.074 | 0 |
| learned_nominal | 1470/1536 (95.7%) | 1399/1536 (91.1%) | 1.106 | 0 |
| learned_shifted | 1470/1536 (95.7%) | 1399/1536 (91.1%) | 1.106 | 0 |
| shifted_greedy | 380/1536 (24.7%) | 338/1536 (22.0%) | 3.561 | 0 |
| oracle | 1536/1536 (100.0%) | 1536/1536 (100.0%) | 1.000 | 0 |

## Paired Wins / Losses (Pooled)

| Comparison | Wins | Losses |
|:---|---:|---:|
| nominal_vs_clean | 19 | 56 |
| shifted_vs_clean | 19 | 56 |
| shifted_vs_nominal | 0 | 0 |
| shifted_vs_greedy | 1102 | 12 |

## Nominal / Shifted Choice Agreement
- Pooled: `1536/1536` (100.00%)
- Seed 199: `512/512` (100.00%)
- Seed 200: `512/512` (100.00%)
- Seed 201: `512/512` (100.00%)

## Gate Summary

- Seed 199: PASS (split=True, matched_init=True, ranks=True, oracle=True, clean>=90=True, nom>=90=True, sh>=90=True, nom>=95%clean=True, sh>=95%clean=True, agree>=95=True, sh>=greedy+15pp=True)
- Seed 200: PASS (split=True, matched_init=True, ranks=True, oracle=True, clean>=90=True, nom>=90=True, sh>=90=True, nom>=95%clean=True, sh>=95%clean=True, agree>=95=True, sh>=greedy+15pp=True)
- Seed 201: FAIL (split=True, matched_init=True, ranks=True, oracle=True, clean>=90=True, nom>=90=True, sh>=90=True, nom>=95%clean=False, sh>=95%clean=False, agree>=95=True, sh>=greedy+15pp=True)
