# J49: Two-Route Graphs (Multi-Step Vote Accumulation vs First Arrival)

## Summary

- Overall gate (both seeds AND both length pairs pass): **PASS**
- Arm: `infonce`, reused J08 seeds=`[3, 4]`, length pairs=`[[3, 4], [3, 5]]`, step cap=`9`, max nodes=`8`
- Primary rule: run exact J45 dynamics for `t=1..9`, retain every directional vote (`left`/`right`) at steps with any nonzero endpoint channel (ignoring `no_signal`, `tie`, and `unknown`), then report `conflict` if both appear, the singleton direction if one appears, or `unknown` otherwise.
- Controls: unchanged J48 `first_arrival` (cannot flag conflict; ties preserved as wrong), `first_decisive` (first left/right vote else unknown), and independent `symbolic_both` (directed reachability both ways on predicted edges).
- Disclosures: reused seeds (3, 4), fixed two-route topology, explicit vote accumulation (not learned), no general reasoning claim.

## Training, Leakage & Edge Accuracy

| Seed | Params | Stable ok | Full-len in train | Unk | Trunc | Unique clauses | Balance | Edge acc | Edge ties | Elapsed (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 563 | 6/6 | 0 | 0 | 0 | 734 | True | 2700/2700 (1.000) | 0 | 16.17 |
| 4 | 563 | 6/6 | 0 | 0 | 0 | 741 | True | 2700/2700 (1.000) | 0 | 3.053 |

## Per-Seed & Per-Length-Pair Gates (180 queries each)

| Seed | Lengths | Primary Dir/120 | Conflict/40 | Unknown/20 | Wrong dir | J48 FA (total/180) | First Dec (total/180) | Sym Both (total/180) | Late err (intro/repair) | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | (3,4) | 120/120 | 40/40 | 20/20 | 0 | 100/180 | 140/180 | 180/180 | 0/40 | PASS |
| 3 | (3,5) | 120/120 | 40/40 | 20/20 | 0 | 100/180 | 140/180 | 180/180 | 0/40 | PASS |
| 4 | (3,4) | 120/120 | 40/40 | 20/20 | 0 | 100/180 | 140/180 | 180/180 | 0/40 | PASS |
| 4 | (3,5) | 120/120 | 40/40 | 20/20 | 0 | 100/180 | 140/180 | 180/180 | 0/40 | PASS |

## Per-Status Primary Prediction Counts (20 each per length pair)

| Seed | Lengths | Status | Truth | L | R | U | C |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | (3,4) | FF | left | 20 | 0 | 0 | 0 |
| 3 | (3,4) | FR | conflict | 0 | 0 | 0 | 20 |
| 3 | (3,4) | FM | left | 20 | 0 | 0 | 0 |
| 3 | (3,4) | RF | conflict | 0 | 0 | 0 | 20 |
| 3 | (3,4) | RR | right | 0 | 20 | 0 | 0 |
| 3 | (3,4) | RM | right | 0 | 20 | 0 | 0 |
| 3 | (3,4) | MF | left | 20 | 0 | 0 | 0 |
| 3 | (3,4) | MR | right | 0 | 20 | 0 | 0 |
| 3 | (3,4) | MM | unknown | 0 | 0 | 20 | 0 |
| 3 | (3,5) | FF | left | 20 | 0 | 0 | 0 |
| 3 | (3,5) | FR | conflict | 0 | 0 | 0 | 20 |
| 3 | (3,5) | FM | left | 20 | 0 | 0 | 0 |
| 3 | (3,5) | RF | conflict | 0 | 0 | 0 | 20 |
| 3 | (3,5) | RR | right | 0 | 20 | 0 | 0 |
| 3 | (3,5) | RM | right | 0 | 20 | 0 | 0 |
| 3 | (3,5) | MF | left | 20 | 0 | 0 | 0 |
| 3 | (3,5) | MR | right | 0 | 20 | 0 | 0 |
| 3 | (3,5) | MM | unknown | 0 | 0 | 20 | 0 |
| 4 | (3,4) | FF | left | 20 | 0 | 0 | 0 |
| 4 | (3,4) | FR | conflict | 0 | 0 | 0 | 20 |
| 4 | (3,4) | FM | left | 20 | 0 | 0 | 0 |
| 4 | (3,4) | RF | conflict | 0 | 0 | 0 | 20 |
| 4 | (3,4) | RR | right | 0 | 20 | 0 | 0 |
| 4 | (3,4) | RM | right | 0 | 20 | 0 | 0 |
| 4 | (3,4) | MF | left | 20 | 0 | 0 | 0 |
| 4 | (3,4) | MR | right | 0 | 20 | 0 | 0 |
| 4 | (3,4) | MM | unknown | 0 | 0 | 20 | 0 |
| 4 | (3,5) | FF | left | 20 | 0 | 0 | 0 |
| 4 | (3,5) | FR | conflict | 0 | 0 | 0 | 20 |
| 4 | (3,5) | FM | left | 20 | 0 | 0 | 0 |
| 4 | (3,5) | RF | conflict | 0 | 0 | 0 | 20 |
| 4 | (3,5) | RR | right | 0 | 20 | 0 | 0 |
| 4 | (3,5) | RM | right | 0 | 20 | 0 | 0 |
| 4 | (3,5) | MF | left | 20 | 0 | 0 | 0 |
| 4 | (3,5) | MR | right | 0 | 20 | 0 | 0 |
| 4 | (3,5) | MM | unknown | 0 | 0 | 20 | 0 |

## Costs & Reproduce

- Total elapsed seconds: `19.247`

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.two_routes --data-root .data --checkpoint-root .checkpoints
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_two_routes.py
```
