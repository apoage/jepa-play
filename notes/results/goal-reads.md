# J55: Goal-Specific Lookup-Value Heads

## Summary

- Overall gate (both seeds pass): **PASS**
- Arm: `infonce`, reused J08 seeds=`[3, 4]`, query seed offset=`+5000` (720 J48 queries/seed x 2 goals = 1440 trials/seed), step cap=`9`
- Value fit: JAX float32 dual ridge (6x6) on `[h, 1]` with penalty=`0.01` (incl bias), cost=`0.25`, 6 short F/R prefixes. Binary target = mean over F/R continuations of `1[chain proves goal] - 0.25`. No weights saved.
- Counts are per single-goal trial. The generic trace runs once per question and is charged to each goal. Across 1440 of 1440 pairs, both goal-specific searches together requested exactly the same set of names as one generic search.
- Limitations: fixed tree topology, external goal selector, synthetic oracle outcome supervision, reused seeds (3, 4), explicit BFS/cache/vote search, offline atomic indexing. Single-sided search is unsafe on conflicts; no general retrieval or speedup claim.

## Gate & Accuracy

| Seed | Stable | Atomic (ties) | Leakage | Matching | Swapped | Generic | M/G calls | Inc vs G | M-S sup | Diff M/S/G | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 6/6 | 6480/6480 (0) | True | 1440/1440 | 1200/1440 | 1440/1440 | 0.5829 | 0 | 240 | 720/720/0 | PASS |
| 4 | 6/6 | 6480/6480 (0) | True | 1440/1440 | 1200/1440 | 1440/1440 | 0.5847 | 0 | 240 | 720/720/0 | PASS |

## Per-Arm Resources & Support Recall

| Seed | Arm | Calls | Readouts | Rows | Support TP/Total | Recall | Unproven FP | Ties |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | matching | 5060 | 5540 | 9160 | 240/240 | 1.0000 | 0 | 0 |
| 3 | swapped | 5060 | 5540 | 9160 | 0/240 | 0.0000 | 0 | 0 |
| 3 | generic | 8680 | 9640 | 16880 | 240/240 | 1.0000 | 0 | 0 |
| 4 | matching | 4970 | 5480 | 9010 | 240/240 | 1.0000 | 0 | 0 |
| 4 | swapped | 4970 | 5480 | 9010 | 0/240 | 0.0000 | 0 | 0 |
| 4 | generic | 8500 | 9520 | 16580 | 240/240 | 1.0000 | 0 | 0 |

## Breakdown by Goal

| Seed | Goal | Arm | Correct/720 | Support TP/120 | Calls |
| --- | --- | --- | --- | --- | --- |
| 3 | left | matching | 720/720 | 120/120 | 2538 |
| 3 | left | swapped | 600/720 | 0/120 | 2522 |
| 3 | left | generic | 720/720 | 120/120 | 4340 |
| 3 | right | matching | 720/720 | 120/120 | 2522 |
| 3 | right | swapped | 600/720 | 0/120 | 2538 |
| 3 | right | generic | 720/720 | 120/120 | 4340 |
| 4 | left | matching | 720/720 | 120/120 | 2530 |
| 4 | left | swapped | 600/720 | 0/120 | 2440 |
| 4 | left | generic | 720/720 | 120/120 | 4250 |
| 4 | right | matching | 720/720 | 120/120 | 2440 |
| 4 | right | swapped | 600/720 | 0/120 | 2530 |
| 4 | right | generic | 720/720 | 120/120 | 4250 |

## Breakdown by Connectivity

| Seed | Subset | Arm | Correct/720 | Support TP/Total | Calls |
| --- | --- | --- | --- | --- | --- |
| 3 | connected | matching | 720/720 | 240/240 | 2410 |
| 3 | connected | swapped | 480/720 | 0/240 | 2410 |
| 3 | connected | generic | 720/720 | 240/240 | 4100 |
| 3 | disconnected | matching | 720/720 | 0/0 | 2650 |
| 3 | disconnected | swapped | 720/720 | 0/0 | 2650 |
| 3 | disconnected | generic | 720/720 | 0/0 | 4580 |
| 4 | connected | matching | 720/720 | 240/240 | 2365 |
| 4 | connected | swapped | 480/720 | 0/240 | 2365 |
| 4 | connected | generic | 720/720 | 240/240 | 4010 |
| 4 | disconnected | matching | 720/720 | 0/0 | 2605 |
| 4 | disconnected | swapped | 720/720 | 0/0 | 2605 |
| 4 | disconnected | generic | 720/720 | 0/0 | 4490 |

## Training Targets & Predictions (No Weights Saved)

| Seed | Prefix | Left tgt | Left pred | Right tgt | Right pred | Generic tgt | Generic pred |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | `F` | 0.2500 | 0.2490 | -0.2500 | -0.2501 | 0.2500 | 0.2489 |
| 3 | `R` | -0.2500 | -0.2501 | 0.2500 | 0.2493 | 0.2500 | 0.2492 |
| 3 | `FF` | 0.2500 | 0.2498 | -0.2500 | -0.2500 | 0.2500 | 0.2499 |
| 3 | `FR` | -0.2500 | -0.2480 | -0.2500 | -0.2483 | -0.2500 | -0.2476 |
| 3 | `RF` | -0.2500 | -0.2483 | -0.2500 | -0.2483 | -0.2500 | -0.2478 |
| 3 | `RR` | -0.2500 | -0.2499 | 0.2500 | 0.2498 | 0.2500 | 0.2499 |
| 4 | `F` | 0.2500 | 0.2491 | -0.2500 | -0.2502 | 0.2500 | 0.2488 |
| 4 | `R` | -0.2500 | -0.2501 | 0.2500 | 0.2492 | 0.2500 | 0.2490 |
| 4 | `FF` | 0.2500 | 0.2498 | -0.2500 | -0.2500 | 0.2500 | 0.2498 |
| 4 | `FR` | -0.2500 | -0.2477 | -0.2500 | -0.2482 | -0.2500 | -0.2471 |
| 4 | `RF` | -0.2500 | -0.2487 | -0.2500 | -0.2481 | -0.2500 | -0.2480 |
| 4 | `RR` | -0.2500 | -0.2500 | 0.2500 | 0.2498 | 0.2500 | 0.2498 |

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.goal_reads --data-root .data --checkpoint-root .checkpoints
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_goal_reads.py
```
