# J190: Frozen Clean Planner Transfer with Orthogonal Alignment

**Overall gate:** PASS

## Scope & Disclosures
- Paired calibration transfer test on fresh seeds `202, 203, 204` using ONE frozen clean J185 `gain` planner per seed.
- Clean planner: `state=64`, `16832` trainable params (predictor + `v` only), Adam `0.001`, `2000` updates, batch `32`.
- Encoder `E`: J188 paired training-only linear invariance encoder (`obs_dim=72`, 8 iid Gaussian nuisance channels, nominal std `2.0`, shifted std `8.0`, `data_span_dim=12`, `bottleneck_dim=4`, `lift=64`).
- Orthogonal row map `R = U @ Vh` fit in float64 on all `5120` view-1 encoded training frames against the corresponding clean training frames ONLY.
- Negative controls: `identity` (`I_64`) and `permuted` (Procrustes on `seed*1000+19` permutation of clean training rows).
- Both noisy starts AND goals are transformed by each fixed map and cast to float32 before calling the frozen planner. No clean test inputs in these arms, no test calibration, no refit.
- Uses privileged paired clean training anchors. Not end-to-end observation learning or an explanation of the J188 training gap.

## Per-Seed Map Orthogonality & Test Alignment Errors

| Seed | Ortho (learned) | Ortho (id) | Ortho (perm) | Aligned Nom Max L2 | Aligned Sh Max L2 | Identity Sh RMS | Permuted Sh RMS |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 202 | 8.882e-16 | 0.000e+00 | 8.917e-16 | 6.535e-08 | 6.535e-08 | 1.9302 | 1.7908 |
| 203 | 8.882e-16 | 0.000e+00 | 8.882e-16 | 6.468e-08 | 6.468e-08 | 1.9565 | 1.7852 |
| 204 | 1.110e-15 | 0.000e+00 | 1.332e-15 | 6.826e-08 | 6.826e-08 | 2.1205 | 1.9341 |

## Per-Seed Planning Results

| Seed | Method | Success | Agree w/ Clean | Hidden Top-1 | Mean Rank | Ties |
|---:|:---|---:|---:|---:|---:|---:|
| 202 | clean | 493/512 (96.3%) | 512/512 (100.00%) | 478/512 (93.4%) | 1.076 | 0 |
| 202 | aligned_nominal | 493/512 (96.3%) | 512/512 (100.00%) | 478/512 (93.4%) | 1.076 | 0 |
| 202 | aligned_shifted | 493/512 (96.3%) | 512/512 (100.00%) | 478/512 (93.4%) | 1.076 | 0 |
| 202 | identity_shifted | 39/512 (7.6%) | 34/512 (6.64%) | 36/512 (7.0%) | 8.729 | 0 |
| 202 | permuted_shifted | 38/512 (7.4%) | 34/512 (6.64%) | 34/512 (6.6%) | 10.320 | 0 |
| 202 | oracle | 512/512 (100.0%) | 478/512 (93.36%) | 512/512 (100.0%) | 1.000 | 0 |
| 203 | clean | 497/512 (97.1%) | 512/512 (100.00%) | 475/512 (92.8%) | 1.088 | 0 |
| 203 | aligned_nominal | 497/512 (97.1%) | 512/512 (100.00%) | 475/512 (92.8%) | 1.088 | 0 |
| 203 | aligned_shifted | 497/512 (97.1%) | 512/512 (100.00%) | 475/512 (92.8%) | 1.088 | 0 |
| 203 | identity_shifted | 42/512 (8.2%) | 33/512 (6.45%) | 37/512 (7.2%) | 9.365 | 0 |
| 203 | permuted_shifted | 47/512 (9.2%) | 43/512 (8.40%) | 42/512 (8.2%) | 9.344 | 0 |
| 203 | oracle | 512/512 (100.0%) | 475/512 (92.77%) | 512/512 (100.0%) | 1.000 | 0 |
| 204 | clean | 499/512 (97.5%) | 512/512 (100.00%) | 486/512 (94.9%) | 1.059 | 0 |
| 204 | aligned_nominal | 499/512 (97.5%) | 512/512 (100.00%) | 486/512 (94.9%) | 1.059 | 0 |
| 204 | aligned_shifted | 499/512 (97.5%) | 512/512 (100.00%) | 486/512 (94.9%) | 1.059 | 0 |
| 204 | identity_shifted | 29/512 (5.7%) | 23/512 (4.49%) | 21/512 (4.1%) | 9.328 | 0 |
| 204 | permuted_shifted | 90/512 (17.6%) | 84/512 (16.41%) | 84/512 (16.4%) | 6.268 | 0 |
| 204 | oracle | 512/512 (100.0%) | 486/512 (94.92%) | 512/512 (100.0%) | 1.000 | 0 |

## Pooled Results (3 seeds, 1536 queries)

| Method | Success | Agree w/ Clean | Hidden Top-1 | Mean Rank | Ties |
|:---|---:|---:|---:|---:|---:|
| clean | 1489/1536 (96.9%) | 1536/1536 (100.00%) | 1439/1536 (93.7%) | 1.074 | 0 |
| aligned_nominal | 1489/1536 (96.9%) | 1536/1536 (100.00%) | 1439/1536 (93.7%) | 1.074 | 0 |
| aligned_shifted | 1489/1536 (96.9%) | 1536/1536 (100.00%) | 1439/1536 (93.7%) | 1.074 | 0 |
| identity_shifted | 110/1536 (7.2%) | 90/1536 (5.86%) | 94/1536 (6.1%) | 9.141 | 0 |
| permuted_shifted | 175/1536 (11.4%) | 161/1536 (10.48%) | 160/1536 (10.4%) | 8.644 | 0 |
| oracle | 1536/1536 (100.0%) | 1439/1536 (93.68%) | 1536/1536 (100.0%) | 1.000 | 0 |

## Paired Wins / Losses (Pooled)

| Comparison | Wins | Losses |
|:---|---:|---:|
| aligned_nominal_vs_clean | 0 | 0 |
| aligned_shifted_vs_clean | 0 | 0 |
| aligned_shifted_vs_identity | 1379 | 0 |
| aligned_shifted_vs_permuted | 1314 | 0 |

## Gate Summary
- Distinct fits across seeds: `True`
- Seed 202: PASS (split=True, frozen=True, ortho=True, oracle=True, clean>=90=True, nom>=90=True, sh>=90=True, nom>=95%clean=True, sh>=95%clean=True, nom_agree>=99=True, sh_agree>=99=True, sh>=id+30pp=True, sh>=perm+30pp=True)
- Seed 203: PASS (split=True, frozen=True, ortho=True, oracle=True, clean>=90=True, nom>=90=True, sh>=90=True, nom>=95%clean=True, sh>=95%clean=True, nom_agree>=99=True, sh_agree>=99=True, sh>=id+30pp=True, sh>=perm+30pp=True)
- Seed 204: PASS (split=True, frozen=True, ortho=True, oracle=True, clean>=90=True, nom>=90=True, sh>=90=True, nom>=95%clean=True, sh>=95%clean=True, nom_agree>=99=True, sh_agree>=99=True, sh>=id+30pp=True, sh>=perm+30pp=True)

## Replication

A second leased GPU run from the main checkout with the same seeds produced
[byte-identical results](frozen-transfer-repeat.json). Both runs passed separately.
These are 1,536 distinct decisions across three synthetic worlds. The 47 clean
errors survived calibration. Search still enumerates all 16 supplied plans.
