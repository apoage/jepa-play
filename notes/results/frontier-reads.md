# J51: Frontier-Gated Private Fact-Store Reads on Trees

## Summary

- Overall gate (both seeds pass): **PASS**
- Ties include every newly discovered name in both policies, including intermediate pruning decisions.
- Arm: `infonce`, reused J08 seeds=`[3, 4]`, query seed offset=`+500` (720 queries/seed), step cap=`9`
- Policy: explicit hand-written frontier lookup policy. Private per-question store exposes only `lookup(name)` returning shuffled matching surface clauses and frozen J44 predicted directions. Fresh state per arm/question; never revisits.
- Arms: `primary` expands only newly discovered names predicted `left`/`right`; `control` expands all newly discovered names. Both stop immediately after the round discovering `Y` or return `cannot tell` on empty frontier / cap 9.
- Limitations: hand-written policy (not trained retrieval), no runtime speedup claim, reused checkpoints/seeds (3, 4), fixed tree topology, and **unsafe on cyclic graphs** (pruning a mixed prefix can hide an alternative consistent path around a cycle).

## Accuracy, Integrity & Gate

| Seed | Stable | Edge acc (ties) | Leakage | Primary (720) | Control (720) | Ties (P/C) | Call ratio (P/C) | Inc | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 6/6 | 6480/6480 (0) | True | 720/720 | 720/720 | 0/0 | 0.7197 (4172/5797) | 0 | PASS |
| 4 | 6/6 | 6480/6480 (0) | True | 720/720 | 720/720 | 0/0 | 0.7261 (4222/5815) | 0 | PASS |

## Connected by Class & Disconnected

| Seed | Arm | Left (120) | Right (120) | Cannot tell (120) | Disconnected (360) | Paired errors (P/C/Both) |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | primary | 120/120 | 120/120 | 120/120 | 360/360 | 0/0/0 |
| 3 | control | 120/120 | 120/120 | 120/120 | 360/360 | 0/0/0 |
| 4 | primary | 120/120 | 120/120 | 120/120 | 360/360 | 0/0/0 |
| 4 | control | 120/120 | 120/120 | 120/120 | 360/360 | 0/0/0 |

## Resource Totals (720 queries/seed)

| Seed | Arm | Calls (mean) | Rows (mean) | Distinct facts (mean) | Rounds (mean) | Saved calls |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | primary | 4172 (5.79) | 8242 (11.45) | 4790 (6.65) | 3607 (5.01) | 1625 (28.0%) |
| 3 | control | 5797 (8.05) | 10837 (15.05) | 5760 (8.00) | 4320 (6.00) | - |
| 4 | primary | 4222 (5.86) | 8372 (11.63) | 4870 (6.76) | 3635 (5.05) | 1593 (27.4%) |
| 4 | control | 5815 (8.08) | 10855 (15.08) | 5760 (8.00) | 4320 (6.00) | - |

## Example Trace (Seed 3, Query 3, L=8, truth=cannot tell)

- Question: `where is the anchor from the tree?`
- Primary calls: 4 | Control calls: 8

| Round | Primary frontier | Primary discovered | Primary next | Control frontier | Control next |
| --- | --- | --- | --- | --- | --- |
| 1 | anchor | cross:left | cross | anchor | cross |
| 2 | cross | umbrella:left | umbrella | cross | umbrella |
| 3 | umbrella | mushroom:left | mushroom | umbrella | mushroom |
| 4 | mushroom | cloud:cannot tell |  | mushroom | cloud |
| 5 | - | - | - | cloud | crown |
| 6 | - | - | - | crown | ladder |
| 7 | - | - | - | ladder | ring |
| 8 | - | - | - | ring |  |

## Example Trace (Seed 4, Query 6, L=8, truth=cannot tell)

- Question: `where is the ladder from the ring?`
- Primary calls: 3 | Control calls: 8

| Round | Primary frontier | Primary discovered | Primary next | Control frontier | Control next |
| --- | --- | --- | --- | --- | --- |
| 1 | ladder | crown:left | crown | ladder | crown |
| 2 | crown | mushroom:left | mushroom | crown | mushroom |
| 3 | mushroom | cat:cannot tell |  | mushroom | cat |
| 4 | - | - | - | cat | umbrella |
| 5 | - | - | - | umbrella | house |
| 6 | - | - | - | house | anchor |
| 7 | - | - | - | anchor | tree |
| 8 | - | - | - | tree |  |

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.frontier_reads --data-root .data --checkpoint-root .checkpoints
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_frontier_reads.py
```
