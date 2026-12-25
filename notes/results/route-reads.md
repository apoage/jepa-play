# J52: Route-Preserving Selective Lookups on Two-Route Graphs

## Summary

- Overall gate (both seeds pass): **PASS**
- Arm: `infonce`, reused J08 seeds=`[3, 4]`, length pairs=`[[3, 3], [4, 4], [3, 4], [3, 5]]`, rng offset=`+18000` (720 queries/seed), step cap=`9`
- Policy: explicit BFS simple-path search over a fresh private incident `lookup(name)` store per question/arm with per-question name caching and path-local learned J46 direction states (`tanh(h @ Wf)` or `Wr`). Collects all left/right votes arriving at Y (never expands Y); both=conflict, none=unknown.
- Arms: `primary` drops non-target extensions predicted unknown or tie; `exhaustive` continues all non-target extensions; `j51` is unchanged J51 pruned first-hit (no conflict output).
- Disclosures: fixed two-route topology, explicit search and vote aggregation (not trained retrieval or learned conflict logic), offline atomic indexing, reused seeds (3, 4), no runtime speedup or general reasoning claim.

## Accuracy, Integrity & Gate

| Seed | Stable | Atomic acc (ties) | Leakage | Primary (720) | Exhaustive (720) | J51 (720) | Ties (P/E/J) | Call ratio (P/E) | Inc | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 6/6 | 5220/5220 (0) | True | 720/720 | 720/720 | 538/720 | 0/0/0 | 0.8798 (3959/4500) | 0 | PASS |
| 4 | 6/6 | 5220/5220 (0) | True | 720/720 | 720/720 | 532/720 | 0/0/0 | 0.8807 (3963/4500) | 0 | PASS |

## J51 Missed Conflicts (Silent Direction vs Abstain/Tie)

| Seed | Split | Total conflicts | Silent left | Silent right | Silent total | Abstain unknown | Tie | Abstain/tie total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | all | 160 | 120 | 40 | 160 | 0 | 0 | 0 |
| 3 | equal | 80 | 80 | 0 | 80 | 0 | 0 | 0 |
| 3 | staggered | 80 | 40 | 40 | 80 | 0 | 0 | 0 |
| 4 | all | 160 | 120 | 40 | 160 | 0 | 0 | 0 |
| 4 | equal | 80 | 80 | 0 | 80 | 0 | 0 | 0 |
| 4 | staggered | 80 | 40 | 40 | 80 | 0 | 0 | 0 |

## Resource Totals (720 queries/seed)

| Seed | Arm | Calls (mean) | Rows (mean) | Readouts (mean) | Distinct facts | Saved vs Exhaustive |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | primary | 3959 (5.50) | 7918 (11.00) | 4679 (6.50) | 4679 | 541 (12.02%) |
| 3 | exhaustive | 4500 (6.25) | 9000 (12.50) | 5220 (7.25) | 5220 | - |
| 3 | j51 | 3667 (5.09) | 7334 (10.19) | 4178 (5.80) | 4387 | - |
| 4 | primary | 3963 (5.50) | 7926 (11.01) | 4683 (6.50) | 4683 | 537 (11.93%) |
| 4 | exhaustive | 4500 (6.25) | 9000 (12.50) | 5220 (7.25) | 5220 | - |
| 4 | j51 | 3655 (5.08) | 7310 (10.15) | 4176 (5.80) | 4375 | - |

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.route_reads --data-root .data --checkpoint-root .checkpoints
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_route_reads.py
```
