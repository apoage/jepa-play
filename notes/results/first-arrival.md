# J48: First-Arrival Stopping Rule on Variable-Length Trees

## Summary

- Overall gate (both seeds pass): **PASS**
- Arm: `infonce`, reused J08 seeds=`[3, 4]`, lengths=`[3, 4, 5, 6, 7, 8]`, step cap=`9`, nodes=`11`
- Stopping rule: hand-set exact rule stopping at first update `t = 1..9` where any component of `H[Y]` is nonzero (no tolerance). If no arrival by `t=9`, returns `cannot tell`.
- Batching note: `first_arrival_one` uses `jax.lax.while_loop` vmapped over all 720 queries; logical `steps` are per-query, while batched GPU compute runs until the longest-running query in the batch reaches `t=9` (no wall-time gain claim).
- Disclosures: reused seeds (3, 4), fixed tree topology (main path `0..L`, leaf branches `L+1..8` off internal nodes `1..L-1`, separate edge `9-10`), hand-set stopping rule, exact-zero-state dependence (`H == 0.0` with no bias and `tanh(0)=0`), no learned halting, and no general reasoning claim.

## Training & Leakage Checks

| Seed | Params | Stable ok | W2[1] trained | Full-len in train | Unk | Trunc | Unique clauses | Distinct names | 9 clauses | Paired balance | Leakage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 563 | 6/6 | False | 0 | 0 | 0 | 751 | True | True | True | True |
| 4 | 563 | 6/6 | True | 0 | 0 | 0 | 747 | True | True | True | True |

## Connected Queries (out of 360) & Controls

| Seed | Primary | Fixed 9 | Fixed 2 | BFS | P-F9 (W/L) | P-F2 (W/L) | L/R/CT (Primary) | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 360/360 (1.000) | 119/360 (0.331) | 120/360 (0.333) | 360/360 (1.000) | +241 (+66.9pp, 241/0) | +240 (+66.7pp, 240/0) | 120/120/120 | PASS |
| 4 | 360/360 (1.000) | 130/360 (0.361) | 120/360 (0.333) | 360/360 (1.000) | +230 (+63.9pp, 230/0) | +240 (+66.7pp, 240/0) | 120/120/120 | PASS |

## Disconnected, Arrival & Edge Diagnostics

| Seed | Disc no-arrival & refused | Uniform exact step | Mixed arrived / timeout | Mean steps (conn/disc/mixed) | Edge acc | Edge ties |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | 360/360 | 240/240 | 120/0 | 5.50 / 9.00 / 5.50 | 6480/6480 (1.000) | 0 |
| 4 | 360/360 | 240/240 | 120/0 | 5.50 / 9.00 / 5.50 | 6480/6480 (1.000) | 0 |

## Per-Length Connected Accuracy & Mixed Arrival

| Seed | L | Primary (conn/60) | Fixed 9 | Fixed 2 | BFS | Disc refused/60 | Mixed arrived/timeout | Mean steps (conn) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 3 | 60/60 | 19/60 | 20/60 | 60/60 | 60/60 | 20/0 | 3.00 |
| 3 | 4 | 60/60 | 20/60 | 20/60 | 60/60 | 60/60 | 20/0 | 4.00 |
| 3 | 5 | 60/60 | 20/60 | 20/60 | 60/60 | 60/60 | 20/0 | 5.00 |
| 3 | 6 | 60/60 | 20/60 | 20/60 | 60/60 | 60/60 | 20/0 | 6.00 |
| 3 | 7 | 60/60 | 20/60 | 20/60 | 60/60 | 60/60 | 20/0 | 7.00 |
| 3 | 8 | 60/60 | 20/60 | 20/60 | 60/60 | 60/60 | 20/0 | 8.00 |
| 4 | 3 | 60/60 | 30/60 | 20/60 | 60/60 | 60/60 | 20/0 | 3.00 |
| 4 | 4 | 60/60 | 20/60 | 20/60 | 60/60 | 60/60 | 20/0 | 4.00 |
| 4 | 5 | 60/60 | 20/60 | 20/60 | 60/60 | 60/60 | 20/0 | 5.00 |
| 4 | 6 | 60/60 | 20/60 | 20/60 | 60/60 | 60/60 | 20/0 | 6.00 |
| 4 | 7 | 60/60 | 20/60 | 20/60 | 60/60 | 60/60 | 20/0 | 7.00 |
| 4 | 8 | 60/60 | 20/60 | 20/60 | 60/60 | 60/60 | 20/0 | 8.00 |

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.first_arrival --data-root .data --checkpoint-root .checkpoints
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_first_arrival.py
```
