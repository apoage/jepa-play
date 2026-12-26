# J184: Plan Margin Diagnostic

**Overall gate:** FAIL

Retrospective diagnostic on frozen J183 arrays (seeds 190, 191, 192; 512 starts each). Fixed cohort sorting (keep 384 / 75%, flag 128 / 25%), **not** online abstention. No fitting, no threshold tuning, no hidden target/simulator used for selection. Primary and repeat J183 JSON files verified identical; replayed once.

## Per-Seed Cohort Results (75% coverage: 384 kept, 128 flagged)

| Seed | Policy | Accepted OK | Accepted Fail | Flagged Fail | Opp. Cost (OK Flagged) | Failure Recall | Gate |
|---:|:---|---:|---:|---:|---:|---:|:---:|
| 190 | full (100%) | 443/512 (86.52%) | 69 | 0 | 0 | 0.0% | - |
| 190 | margin (sqrt L2 gap) | 360/384 (93.75%) | 24 | 45 | 83 | 65.2% | FAIL |
| 190 | control (winner L2) | 344/384 (89.58%) | 40 | 29 | 99 | 42.0% | - |
| 190 | uniform random (exp.) | 332.25/384 (86.52%) | 51.75 | 17.25 | 110.75 | 25.0% | - |
| 191 | full (100%) | 444/512 (86.72%) | 68 | 0 | 0 | 0.0% | - |
| 191 | margin (sqrt L2 gap) | 362/384 (94.27%) | 22 | 46 | 82 | 67.6% | FAIL |
| 191 | control (winner L2) | 332/384 (86.46%) | 52 | 16 | 112 | 23.5% | - |
| 191 | uniform random (exp.) | 333.00/384 (86.72%) | 51.00 | 17.00 | 111.00 | 25.0% | - |
| 192 | full (100%) | 462/512 (90.23%) | 50 | 0 | 0 | 0.0% | - |
| 192 | margin (sqrt L2 gap) | 362/384 (94.27%) | 22 | 28 | 100 | 56.0% | FAIL |
| 192 | control (winner L2) | 341/384 (88.80%) | 43 | 7 | 121 | 14.0% | - |
| 192 | uniform random (exp.) | 346.50/384 (90.23%) | 37.50 | 12.50 | 115.50 | 25.0% | - |

## Pooled Results (3 seeds, 1536 queries; 1152 kept, 384 flagged)

| Policy | Accepted OK | Accepted Fail | Flagged Fail | Opp. Cost (OK Flagged) | Failure Recall |
|:---|---:|---:|---:|---:|---:|
| full (100%) | 1349/1536 (87.83%) | 187 | 0 | 0 | 0.0% |
| margin (sqrt L2 gap) | 1084/1152 (94.10%) | 68 | 119 | 265 | 63.6% |
| control (winner L2) | 1017/1152 (88.28%) | 135 | 52 | 332 | 27.8% |
| uniform random (exp.) | 1011.75/1152 (87.83%) | 140.25 | 46.75 | 337.25 | 25.0% |

## Paired Policy Overlap (Margin vs Winner-L2 Control)

| Seed | Accepted Both | Margin Only | Control Only | Flagged Both | Acc. Fail Both | Acc. Fail Margin Only | Acc. Fail Control Only |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 190 | 297 | 87 | 87 | 41 | 16 | 8 | 24 |
| 191 | 291 | 93 | 93 | 35 | 18 | 4 | 34 |
| 192 | 288 | 96 | 96 | 32 | 19 | 3 | 24 |
| pooled | 876 | 276 | 276 | 108 | 53 | 15 | 82 |

## Ranking Diagnostics (Oracle Diagnostic Only for Runner-Up Rescue)

| Seed | Tau-b (Hits) | Tau-b (Misses) | Runner-Up Rescued | Pred L2 (Hits/Misses) | Actual L2 (Hits/Misses) | Multi-Sol Goals (Fails) |
|---:|---:|---:|---:|---:|---:|---:|
| 190 | 0.943 | 0.912 | 50/69 (72.5%) | 0.1522 / 0.1698 | 0.0030 / 0.1763 | 56 (7) |
| 191 | 0.946 | 0.902 | 55/68 (80.9%) | 0.1678 / 0.1780 | 0.0029 / 0.1834 | 55 (9) |
| 192 | 0.939 | 0.913 | 38/50 (76.0%) | 0.1591 / 0.1537 | 0.0042 / 0.1783 | 72 (2) |

## Per-Seed Gate Breakdown

- Seed 190: FAIL (accepted>=365=False, recall>=50%=True, fewer_failures_than_control=True)
- Seed 191: FAIL (accepted>=365=False, recall>=50%=True, fewer_failures_than_control=True)
- Seed 192: FAIL (accepted>=365=False, recall>=50%=True, fewer_failures_than_control=True)
