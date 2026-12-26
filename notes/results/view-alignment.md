# J189: Training-Only Orthogonal View Alignment Probe

**Overall gate:** PASS

## Scope & Disclosures
- Retrospective privileged probe on J188 seeds `199, 200, 201` (not a deployment encoder or explanation of predictor training).
- Encoder `E` and PCA control `P` are fitted strictly from paired training observations (no labels, actions, goals, `z`, `Q`, `mix`, or test data).
- Orthogonal Procrustes row map `R = U @ Vh` is fitted in float64 from `encoded_training_view1.T @ clean_training_z` over all 5120 training frames (no centering, translation, scaling, or test data).
- **Rank deficiency disclosed:** encoded and clean states are numerically rank `4` inside a `64`-D ambient space; `R` is therefore nonunique on the `60`-D orthogonal complement of the occupied span.
- Even a PASS establishes approximate recoverability only on tested data, with no causal or trained-performance claim.

## Frozen J188 Verification
- `paired-views.json` == `paired-views-repeat.json`: `True`
- J188 replay valid: `True` (J188 overall pass: `False`)

## Per-Seed Data Checks & Pairwise Isometry (Before Alignment)

| Seed | Data OK | Split Match | Ranks Match | Max Diag Err | Max True Sq Err | Pairwise Max Disc (Nom) | Pairwise Max Disc (Sh) |
|---:|:---:|:---:|:---:|---:|---:|---:|---:|
| 199 | True | True | True | 4.917e-09 | 4.999e-09 | 4.497e-08 | 4.497e-08 |
| 200 | True | True | True | 3.933e-09 | 5.000e-09 | 4.743e-08 | 4.743e-08 |
| 201 | True | True | True | 4.628e-09 | 4.998e-09 | 4.547e-08 | 4.547e-08 |

## Per-Seed Alignment Results (float64, 1024 test rows per condition)

| Seed | Condition | Arm | RMS L2 | Max L2 | Max |R.T@R-I| |
|---:|:---|:---|---:|---:|---:|
| 199 | nominal | learned | 5.012625e-08 | 7.193886e-08 | 8.882e-16 |
| 199 | nominal | identity | 2.015681e+00 | 2.236290e+00 | 0.000e+00 |
| 199 | nominal | permuted | 2.013122e+00 | 2.736236e+00 | 9.992e-16 |
| 199 | nominal | pca | 4.302577e+00 | 9.694077e+00 | 1.110e-15 |
| 199 | shifted | learned | 5.012625e-08 | 7.193886e-08 | 8.882e-16 |
| 199 | shifted | identity | 2.015681e+00 | 2.236290e+00 | 0.000e+00 |
| 199 | shifted | permuted | 2.013122e+00 | 2.736236e+00 | 9.992e-16 |
| 199 | shifted | pca | 1.614863e+01 | 3.626096e+01 | 1.110e-15 |
| 200 | nominal | learned | 4.959758e-08 | 6.473152e-08 | 7.170e-16 |
| 200 | nominal | identity | 1.900433e+00 | 2.153046e+00 | 0.000e+00 |
| 200 | nominal | permuted | 2.038186e+00 | 2.745949e+00 | 6.661e-16 |
| 200 | nominal | pca | 4.142437e+00 | 8.926995e+00 | 8.882e-16 |
| 200 | shifted | learned | 4.959758e-08 | 6.473152e-08 | 7.170e-16 |
| 200 | shifted | identity | 1.900433e+00 | 2.153046e+00 | 0.000e+00 |
| 200 | shifted | permuted | 2.038186e+00 | 2.745949e+00 | 6.661e-16 |
| 200 | shifted | pca | 1.585291e+01 | 3.649436e+01 | 8.882e-16 |
| 201 | nominal | learned | 4.939126e-08 | 6.682564e-08 | 8.882e-16 |
| 201 | nominal | identity | 1.997899e+00 | 2.240814e+00 | 0.000e+00 |
| 201 | nominal | permuted | 1.657580e+00 | 2.702742e+00 | 8.882e-16 |
| 201 | nominal | pca | 4.155378e+00 | 9.949453e+00 | 8.882e-16 |
| 201 | shifted | learned | 4.939126e-08 | 6.682564e-08 | 8.882e-16 |
| 201 | shifted | identity | 1.997899e+00 | 2.240814e+00 | 0.000e+00 |
| 201 | shifted | permuted | 1.657580e+00 | 2.702742e+00 | 8.882e-16 |
| 201 | shifted | pca | 1.591936e+01 | 4.126590e+01 | 8.882e-16 |

## Gate Summary

- Seed 199: PASS (data=True, ortho=True, learned_l2=True, pairwise=True, controls=True)
- Seed 200: PASS (data=True, ortho=True, learned_l2=True, pairwise=True, controls=True)
- Seed 201: PASS (data=True, ortho=True, learned_l2=True, pairwise=True, controls=True)
