# J169: Step Disagreement on Frozen J08 Core

- **Verdict**: `FAIL`
- **Model**: J08 `infonce`, seeds `[0, 1, 2]`, steps `[1, 2, 3, 4]`, length 72 (CPU-only frozen inference)
- **Chunk size**: `256`
- **Total batched core calls**: `39` (1 run through 4 steps per text)
- **Readout overhead**: `56016` extra cosine score evaluations beyond K=4 (3 extra steps x 2 candidates x 9336 questions)
- **Total questions**: `9336`

## Gate checks

- `coverage_complete`: `True`
- `parity_ok`: `True`
- `leakage_ok`: `True`
- `flag_ge_80pct_errors_pooled`: `False`
- `retain_ge_90pct_correct_each_seed`: `True`
- `flag_gt_matched_margin_errors_pooled`: `False`
- `passed`: `False`

## Pooled flagging results (K=4 base decisions)

| Method | Flagged | Errors Flagged | Silent Errors | Correct Flagged | Correct Retained | Coverage | Accepted Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `primary` (step disagreement) | 2 | 1 / 1040 (0.0962%) | 1039 | 1 | 8295 / 8296 (99.9879%) | 99.9786% | 88.8687% |
| `matched_margin` (offline control) | 2 | 1 / 1040 (0.0962%) | 1039 | 1 | 8295 / 8296 (99.9879%) | 99.9786% | 88.8687% |
| `always_accept` | 0 | 0 / 1040 (0.0000%) | 1040 | 0 | 8296 / 8296 (100.0000%) | 100.0000% | 88.8603% |

## K1..4 accuracies (by seed and pooled)

| Split | K=1 | K=2 | K=3 | K=4 |
| --- | ---: | ---: | ---: | ---: |
| seed 0 | 2600/3120 (83.3333%) | 2600/3120 (83.3333%) | 2600/3120 (83.3333%) | 2601/3120 (83.3654%) |
| seed 1 | 2601/3120 (83.3654%) | 2600/3120 (83.3333%) | 2600/3120 (83.3333%) | 2600/3120 (83.3333%) |
| seed 2 | 3095/3096 (99.9677%) | 3095/3096 (99.9677%) | 3095/3096 (99.9677%) | 3095/3096 (99.9677%) |
| pooled | 8296/9336 (88.8603%) | 8295/9336 (88.8496%) | 8295/9336 (88.8496%) | 8296/9336 (88.8603%) |

## Per seed primary vs matched margin

| Seed | OOV | Trunc | Calls | Parity | Flagged | Primary Err Flag | Matched Err Flag | Primary Corr Retain | Coverage | Accepted Acc |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 5200 | 0 | 13 | True | 1 | 0/519 | 0/519 | 2600/2601 (99.9616%) | 99.9679% | 83.3601% |
| 1 | 5200 | 0 | 13 | True | 1 | 1/520 | 1/520 | 2600/2600 (100.0000%) | 99.9679% | 83.3601% |
| 2 | 4128 | 0 | 13 | True | 0 | 0/1 | 0/1 | 3095/3095 (100.0000%) | 100.0000% | 99.9677% |

## Wording 4 vs other wordings (pooled, primary)

| Slice | n | K4 Errors | Errors Flagged | Silent Errors | Correct Retained | Coverage | Accepted Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wording 4 | 1040 | 1036 | 0 (0.0000%) | 1036 | 3/4 (75.0000%) | 99.9038% | 0.2887% |
| other wordings | 8296 | 4 | 1 (25.0000%) | 3 | 8292/8292 (100.0000%) | 99.9879% | 99.9638% |

## Limits

- Reused J167 development set; no generalization claims.
- `matched_margin` is an offline matched-count comparator only.
- Policy sees only the 4x2 cosine scores for a single question.
