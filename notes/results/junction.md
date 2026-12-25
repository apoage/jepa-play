# J53: Contradictory Evidence Before the Target (Internal Junction)

## Summary

- Overall gate (both seeds pass): **PASS**
- Arm: `infonce`, reused J08 seeds=`[3, 4]`, base length pairs=`[[3, 3], [3, 4]]`, base rng offset=`+19000`, ext rng offset=`+19500` (720 paired queries/seed), step cap=`9`
- Topology: old target becomes internal junction Z; one edge between Z and fresh unused name Y is appended once forward and once reverse per base question. Query asks X vs Y.
- Primary: J52 selective simple-path BFS accumulating directional votes per discovered name; flags conflict if ANY discovered name receives both L and R, else J52 endpoint output at Y.
- Control: unchanged J52 primary (endpoint-only votes at Y) on a separate fresh incident store per question.
- Scope: narrow claim limited to this fixed junction topology and explicit safety rule. Not general inconsistency detection, not end-to-end JEPA, no runtime speedup claim.

## Accuracy, Integrity & Gate

| Seed | Stable | Atomic acc (ties) | Leakage | Primary (720) | Control (720) | Conflicts P/C (160) | False flags | Ties (P/C) | Call inc | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 6/6 | 5400/5400 (0) | True | 720/720 | 560/720 | 160/0 | 0 | 0/0 | 0 | PASS |
| 4 | 6/6 | 5400/5400 (0) | True | 720/720 | 560/720 | 160/0 | 0 | 0/0 | 0 | PASS |

## Control on Corrupt (Conflict) Queries

| Seed | Split | Total | Flagged conflict | Silent left | Silent right | Silent total | Unknown |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | all | 160 | 0 | 80 | 80 | 160 | 0 |
| 3 | equal | 80 | 0 | 40 | 40 | 80 | 0 |
| 3 | staggered | 80 | 0 | 40 | 40 | 80 | 0 |
| 4 | all | 160 | 0 | 80 | 80 | 160 | 0 |
| 4 | equal | 80 | 0 | 40 | 40 | 80 | 0 |
| 4 | staggered | 80 | 0 | 40 | 40 | 80 | 0 |

## Clean Queries by Class (Primary / Control)

| Seed | Class | Primary | Control |
| --- | --- | --- | --- |
| 3 | left | 120/120 | 120/120 |
| 3 | right | 120/120 | 120/120 |
| 3 | unknown | 320/320 | 320/320 |
| 4 | left | 120/120 | 120/120 |
| 4 | right | 120/120 | 120/120 |
| 4 | unknown | 320/320 | 320/320 |

## Equal vs Staggered & Resource Totals

| Seed | Pair | Arm | Correct/Total | Calls (mean) | Readouts (mean) |
| --- | --- | --- | --- | --- | --- |
| 3 | (3,3) | primary | 360/360 | 2012 (5.59) | 3200 (8.89) |
| 3 | (3,3) | control | 280/360 | 2012 (5.59) | 3200 (8.89) |
| 3 | (3,4) | primary | 360/360 | 2286 (6.35) | 3546 (9.85) |
| 3 | (3,4) | control | 280/360 | 2286 (6.35) | 3546 (9.85) |
| 4 | (3,3) | primary | 360/360 | 2018 (5.61) | 3214 (8.93) |
| 4 | (3,3) | control | 280/360 | 2018 (5.61) | 3214 (8.93) |
| 4 | (3,4) | primary | 360/360 | 2318 (6.44) | 3588 (9.97) |
| 4 | (3,4) | control | 280/360 | 2318 (6.44) | 3588 (9.97) |

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.junction --data-root .data --checkpoint-root .checkpoints
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_junction.py
```
