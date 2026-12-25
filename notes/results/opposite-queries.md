# J167: Opposite Queries on Frozen J08 Core

- **Verdict**: `FAIL`
- **Model**: J08 `infonce`, seeds `[0, 1, 2]`, K=4, length 72 (CPU-only frozen inference)
- **Chunk size**: `256`
- **Total core calls**: `39`
- **Total scenes / questions**: `4668` scenes / `9336` questions

## Gate checks

- `leakage_ok`: `True`
- `primary_ge_90`: `False`
- `margin_ge_5pp_over_independent`: `False`
- `above_independent_each_seed`: `False`
- `above_both_anchor_controls_pooled`: `False`
- `passed`: `False`

## Pooled results (float64 scoring on saved float32 cosine similarities)

| Method | Correct / Total | Question Acc | Both-correct Scenes | Ties (q) |
| --- | ---: | ---: | ---: | ---: |
| `independent` | 8296 / 9336 | 88.8603% | 4144 / 4668 (88.7746%) | 0 |
| `primary` | 8300 / 9336 | 88.9032% | 4150 / 4668 (88.9032%) | 0 |
| `forward_anchor` | 8290 / 9336 | 88.7961% | 4145 / 4668 (88.7961%) | 0 |
| `reverse_anchor` | 8302 / 9336 | 88.9246% | 4151 / 4668 (88.9246%) | 0 |
| `first_mentioned` | 4668 / 9336 | 50.0000% | 0 / 4668 (0.0000%) | 0 |

## Paired comparison (primary minus control, question level)

| Control | Wins | Losses | Net | Delta Acc |
| --- | ---: | ---: | ---: | ---: |
| `independent` | 6 | 2 | +4 | +0.0428% |
| `forward_anchor` | 10 | 0 | +10 | +0.1071% |
| `reverse_anchor` | 2 | 4 | -2 | -0.0214% |
| `first_mentioned` | 4150 | 518 | +3632 | +38.9032% |

## Per seed

| Seed | Held Facts | Scenes | OOV | Trunc | Core Calls | Indep Acc | Primary Acc | Fwd Anchor | Rev Anchor | First-Ment |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 130 | 1560 | 5200 | 0 | 13 | 83.3654% | 83.3333% | 83.3333% | 83.3974% | 50.0000% |
| 1 | 130 | 1560 | 5200 | 0 | 13 | 83.3333% | 83.4615% | 83.1410% | 83.5256% | 50.0000% |
| 2 | 129 | 1548 | 4128 | 0 | 13 | 99.9677% | 100.0000% | 100.0000% | 99.9354% | 50.0000% |

## Paired answers by wording

| Seed | Wording | Correct questions |
| ---: | ---: | ---: |
| 0 | 4 | 0/520 |
| 0 | 7 | 520/520 |
| 0 | 11 | 520/520 |
| 0 | 12 | 520/520 |
| 0 | 13 | 520/520 |
| 0 | 17 | 520/520 |
| 1 | 1 | 520/520 |
| 1 | 4 | 4/520 |
| 1 | 5 | 520/520 |
| 1 | 12 | 520/520 |
| 1 | 13 | 520/520 |
| 1 | 19 | 520/520 |
| 2 | 1 | 516/516 |
| 2 | 2 | 516/516 |
| 2 | 6 | 516/516 |
| 2 | 11 | 516/516 |
| 2 | 17 | 516/516 |
| 2 | 19 | 516/516 |

Post-hoc observation. All paired errors occurred on wording 4, which puts each position before its object. This association alone does not isolate the cause. Seed 2 did not hold out wording 4.

## Limits

- Inference uses supplied opposite question pairs and two sorted object candidates.
- No claim of discovering logic, learned consistency, or general compositional reasoning.
- New cross of two existing level 2 splits (`test_combination` pair facts x `test_wording` templates) on reused development material.
