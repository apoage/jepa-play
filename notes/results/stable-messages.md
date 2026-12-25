# J46: Stable Messages (Regularized Equivalent Paths & Mixed-Path Uncertainty)

## Summary

- Overall gate: **PASS**
- Arm: `infonce`, K=`4`, length=`72`, seeds=`[0, 1, 2]`
- Network: 16 channels, padded to 5 nodes, `563` parameters (`Wf`, `Wr`, `V`, `b`). Exact J45 architecture, no extra parameters.
- Training: same 6 abstract 1/2-hop patterns (`f, r, ff, rr, fr, rf`), `optax.adam(0.01)`, 500 steps, init `seed + 13000` std `0.25`.
- Loss change only: `mean(CE) + 10.0 * R`, where `R = mean(square(stack([h_ff - h_f, h_rr - h_r, h_fr, h_rf])))` over the four rows and 16 channels.
- Disclosure: This explicitly supplies an inductive bias encouraging same-direction fixed points and a zero absorbing state for mixed paths. Repeated benchmark; hypothesis was informed by J45's failure (163/480 uncertain long chains). Same supplied endpoints `(X, Y)`, fixed horizon `L`, candidate restriction `[a, b]` on frozen J08 reads, and J44 BFS ceiling. No claim of autonomous discovery of logic, generalization to arbitrary graphs, or JEPA superiority.

## Training & Leakage Checks

| Seed | Params | Train ok | Loss before step 1 | Loss before step 500 | CE before step 500 | R before step 500 | Full recipes | Unk | Trunc | BFS=J44 | Leakage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 563 | 6/6 | 1.4672 | 0.0046 | 0.0042 | 0.000035 | 0 | 0 | 0 | True | True |
| 1 | 563 | 6/6 | 2.3995 | 0.0053 | 0.0049 | 0.000047 | 0 | 0 | 0 | True | True |
| 2 | 563 | 6/6 | 1.9826 | 0.0047 | 0.0043 | 0.000037 | 0 | 0 | 0 | True | True |

## Whole-Chain Accuracy (out of 240)

| Seed | L | Primary | J45 Primary | P-J45 (W/L) | 2-step | Transposed | Direct | BFS | L/R/CT | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 3 | 240/240 (1.000) | 192/240 (0.800) | +48 (48/0) | 80/240 | 80/240 | 179/240 | 240/240 | 80/80/80 | PASS |
| 0 | 4 | 240/240 (1.000) | 192/240 (0.800) | +48 (48/0) | 80/240 | 80/240 | 156/240 | 240/240 | 80/80/80 | PASS |
| 1 | 3 | 240/240 (1.000) | 94/240 (0.392) | +146 (146/0) | 80/240 | 80/240 | 211/240 | 240/240 | 80/80/80 | PASS |
| 1 | 4 | 240/240 (1.000) | 100/240 (0.417) | +140 (140/0) | 80/240 | 80/240 | 199/240 | 240/240 | 80/80/80 | PASS |
| 2 | 3 | 240/240 (1.000) | 189/240 (0.787) | +51 (51/0) | 80/240 | 80/240 | 111/240 | 240/240 | 80/80/80 | PASS |
| 2 | 4 | 240/240 (1.000) | 196/240 (0.817) | +44 (44/0) | 80/240 | 80/240 | 75/240 | 240/240 | 80/80/80 | PASS |

## Predicted Edge Orientation Accuracy

| Seed | L | Edge correct | Ties |
| --- | --- | --- | --- |
| 0 | 3 | 720/720 (1.000) | 0 |
| 0 | 4 | 960/960 (1.000) | 0 |
| 1 | 3 | 720/720 (1.000) | 0 |
| 1 | 4 | 960/960 (1.000) | 0 |
| 2 | 3 | 720/720 (1.000) | 0 |
| 2 | 4 | 960/960 (1.000) | 0 |

## Costs & Limitations

- Total elapsed seconds: `19.004`
- Extra compute vs J45: four 16-channel residuals and their mean square per training step. Predictions use weights after step 500.
- Limitations: repeated benchmark on the same 3 seeds and 480 cards; inductive bias (`R`) directly encodes fixed-point and zero-absorbing structure; paths only, fixed horizon `L`, candidate-restricted atomic reads.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.stable_messages
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_stable_messages.py tests/test_chain_messages.py
```
