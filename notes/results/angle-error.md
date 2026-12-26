# J181 · Direction and length errors in 16-step launch choice

**Both runs passed the diagnostic.** On missed queries, most squared error between the predicted and true endpoint of the correct launch was angular. Giving the predicted pairs unit length at scoring time rarely changed a wrong choice into a correct one.

| Run | Correct before correction | Misses | Angular share on misses | Rescued | Newly wrong |
|---|---:|---:|---:|---:|---:|
| [First fit](angle-error.json) | 1,289/1,536 | 247 | 96.41% | 3 | 1 |
| [Independent retraining](angle-error-repeat.json) | 1,292/1,536 | 244 | 96.32% | 4 | 1 |

Every seed required at least 20 misses, at least 75% angular share of summed squared error on misses and at most 25% of misses rescued. In the repeat, seeds 184, 185 and 186 had 115, 36 and 93 misses, angular shares of 97.14%, 88.53% and 96.15%, and 1, 3 and 0 rescues respectively. Both runs use the same 384 starts and four goals per start. Retraining does not add test cases.

The predictor used the training observations to fit a linear subspace. Only the diagnostic used the simulator basis to separate the two angle pairs after prediction. Distances were saved to ten decimals before selection. These measurements describe the correct candidate. A competing candidate can also change the ranking, and the diagnostic does not establish a cause of the mistakes.

The first worker attempt stopped before scoring on a transposed basis shape check. The worker fixed it before the first complete run. The detailed tables below describe that run.

## Protocol
- Fresh seeds `[184, 185, 186]`, J171 trainer unchanged, J179 `make_branch_dataset` (`seed*1000+8`), `128` starts x `4` launches x `16` steps.
- Evaluation strictly in numpy float64: map terminal predictions `p` and true endpoints `y` through `Q.T` to two sin/cos pairs.
- Decompose `||p - y||^2 = radial + angular + off_span`; unit-radius diagnostic correction normalizes predicted pairs to unit length without target radius and is never fed back.
- No causal claim or action learning claim.

## Per-Seed Results

| Seed | Rank | Dense QR delta | Recon err | Method | Exact | Acc | Ties | All-4 Starts |
|---:|---:|---:|---:|:---|---:|---:|---:|---:|
| 184 | 4 | 0.00e+00 | 1.19e-15 | feedback | 394/512 | 76.95% | 0 | 60/128 |
| 184 | 4 | 0.00e+00 | 1.19e-15 | unit_radius | 395/512 | 77.15% | 0 | 61/128 |
| 184 | 4 | 0.00e+00 | 1.19e-15 | oracle | 512/512 | 100.00% | 0 | 128/128 |
| 185 | 4 | 0.00e+00 | 1.06e-15 | feedback | 477/512 | 93.16% | 0 | 96/128 |
| 185 | 4 | 0.00e+00 | 1.06e-15 | unit_radius | 478/512 | 93.36% | 0 | 97/128 |
| 185 | 4 | 0.00e+00 | 1.06e-15 | oracle | 512/512 | 100.00% | 0 | 128/128 |
| 186 | 4 | 0.00e+00 | 1.01e-15 | feedback | 418/512 | 81.64% | 0 | 72/128 |
| 186 | 4 | 0.00e+00 | 1.01e-15 | unit_radius | 418/512 | 81.64% | 0 | 72/128 |
| 186 | 4 | 0.00e+00 | 1.01e-15 | oracle | 512/512 | 100.00% | 0 | 128/128 |

## Error Decomposition (TRUE branch of each query)

| Seed | Subset | Count | Angular Share | Radial Share | Off-Span Share | Sum Total |
|---:|:---|---:|---:|---:|---:|---:|
| 184 | missed_true | 118 | 97.24% | 2.76% | 0.00% | 12.247575 |
| 184 | hit_true | 394 | 91.04% | 8.96% | 0.00% | 10.652901 |
| 184 | all | 512 | 94.36% | 5.64% | 0.00% | 22.900476 |
| 185 | missed_true | 35 | 88.57% | 11.43% | 0.00% | 1.126034 |
| 185 | hit_true | 477 | 63.63% | 36.37% | 0.00% | 5.768581 |
| 185 | all | 512 | 67.71% | 32.29% | 0.00% | 6.894615 |
| 186 | missed_true | 94 | 96.19% | 3.81% | 0.00% | 5.936825 |
| 186 | hit_true | 418 | 91.05% | 8.95% | 0.00% | 9.475938 |
| 186 | all | 512 | 93.03% | 6.97% | 0.00% | 15.412763 |
| pooled | missed_true | 247 | 96.41% | 3.59% | 0.00% | 19.310434 |
| pooled | hit_true | 1289 | 84.94% | 15.06% | 0.00% | 25.897420 |
| pooled | all | 1536 | 89.84% | 10.16% | 0.00% | 45.207854 |

## Paired Rescues & Regressions (unit_radius vs feedback)

| Seed | Original Misses | Rescued | Regressed | Rescued % |
|---:|---:|---:|---:|---:|
| 184 | 118 | 1 | 0 | 0.85% |
| 185 | 35 | 1 | 0 | 2.86% |
| 186 | 94 | 1 | 1 | 1.06% |
| pooled | 247 | 3 | 1 | 1.21% |

## Gate Summary
- Distinct fits across seeds: `True`
- All seeds passed: `True`
- Too few misses inconclusive: `False`

- Seed 184: PASS (leak=True, id=True, recon=True, oracle=True, misses>=20=True, ang>=75%=True, rescued<=25%=True)
- Seed 185: PASS (leak=True, id=True, recon=True, oracle=True, misses>=20=True, ang>=75%=True, rescued<=25%=True)
- Seed 186: PASS (leak=True, id=True, recon=True, oracle=True, misses>=20=True, ang>=75%=True, rescued<=25%=True)
