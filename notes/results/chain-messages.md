# J45: Chain Messages (Learned Directed Message Passing Over Frozen J08 Reads)

## Summary

- Overall gate: **FAIL**
- Arm: `infonce`, K=`4`, length=`72`, seeds=`[0, 1, 2]`
- Network: 16 channels, padded to 5 nodes, `563` parameters (`Wf`, `Wr`, `V`, `b`). No bias in message update, no self-loop, no node IDs, no residual.
- Training: full batch of all 6 abstract directed path patterns (length 1 & 2), `optax.adam(0.01)`, 500 updates via `jax.lax.scan`, init `jax.random.key(seed + 13000)` normal std `0.25`.
- Disclosure: fixed graph structure (paths padded to 5 nodes), supplied endpoints `(X, Y)` and horizon `L`, untrained longer paths (`L=3, 4`), candidate restriction on atomic reads (`[a, b]`), workload uses frozen J08 atomic reads (5,040 single-clause inputs across 3 seeds), atomic facts may have been seen in training, J44 BFS is reported as a ceiling, message passing can propagate at most one hop per step, and no JEPA superiority claim is made.

## Training & Leakage Checks

| Seed | Params | Train ok | Loss start | Loss end | Full recipes in train | Unknown | Truncated | BFS matches J44 | Leakage pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 563 | 6/6 | 1.1024 | 0.0003 | 0 | 0 | 0 | True | True |
| 1 | 563 | 6/6 | 1.1111 | 0.0003 | 0 | 0 | 0 | True | True |
| 2 | 563 | 6/6 | 1.0677 | 0.0003 | 0 | 0 | 0 | True | True |

## Whole-Chain Accuracy (out of 240)

| Seed | L | Primary | 2-step | Transposed | Direct (J44) | BFS (J44) | P-2step | P-Transp | L/R/CT (Primary) | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 3 | 192/240 (0.800) | 80/240 (0.333) | 32/240 (0.133) | 179/240 (0.746) | 240/240 (1.000) | +112 | +160 | 80/80/32 | FAIL |
| 0 | 4 | 192/240 (0.800) | 80/240 (0.333) | 32/240 (0.133) | 156/240 (0.650) | 240/240 (1.000) | +112 | +160 | 80/80/32 | FAIL |
| 1 | 3 | 94/240 (0.392) | 80/240 (0.333) | 95/240 (0.396) | 211/240 (0.879) | 240/240 (1.000) | +14 | -1 | 80/0/14 | FAIL |
| 1 | 4 | 100/240 (0.417) | 80/240 (0.333) | 24/240 (0.100) | 199/240 (0.829) | 240/240 (1.000) | +20 | +76 | 80/0/20 | FAIL |
| 2 | 3 | 189/240 (0.787) | 80/240 (0.333) | 29/240 (0.121) | 111/240 (0.463) | 240/240 (1.000) | +109 | +160 | 80/80/29 | FAIL |
| 2 | 4 | 196/240 (0.817) | 80/240 (0.333) | 36/240 (0.150) | 75/240 (0.312) | 240/240 (1.000) | +116 | +160 | 80/80/36 | FAIL |

## Predicted Edge Orientation Accuracy

| Seed | L | Edge correct | Ties |
| --- | --- | --- | --- |
| 0 | 3 | 720/720 (1.000) | 0 |
| 0 | 4 | 960/960 (1.000) | 0 |
| 1 | 3 | 720/720 (1.000) | 0 |
| 1 | 4 | 960/960 (1.000) | 0 |
| 2 | 3 | 720/720 (1.000) | 0 |
| 2 | 4 | 960/960 (1.000) | 0 |

## Runtime & Reproduce

- Total elapsed seconds: `27.191`
- Reproduce:
```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.chain_messages
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_chain_messages.py
```
