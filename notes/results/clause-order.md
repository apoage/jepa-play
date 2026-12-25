# J168: Clause-Order Intervention on J167 Wording 4

- **Verdict**: `PASS`
- **Model**: J08 `infonce`, seeds `[0, 1]`, K=4, length 72 (CPU-only frozen inference)
- **Subset**: level 2 wording `4` (reused development slice selected after seeing J167 failures)
- **Chunk size**: `256`
- **Total core calls**: `14`
- **Total scenes / questions**: `520` scenes / `1040` questions (3 variants encoded per question)

## Gate checks

- `j167_coverage_and_baseline_match`: `True`
- `invariants_ok`: `True`
- `leakage_and_truncation_ok`: `True`
- `rewritten_ge_90_each_seed`: `True`
- `margin_ge_50pp_over_baseline_each_seed`: `True`
- `margin_ge_50pp_over_control_each_seed`: `True`
- `passed`: `True`

## Pooled results (independent cosine, ties wrong)

| Variant | Correct / Total | Question Acc | Both-correct Scenes | Ties (q) |
| --- | ---: | ---: | ---: | ---: |
| `baseline` | 4 / 1040 | 0.3846% | 0 / 520 (0.0000%) | 0 |
| `rewritten` | 1040 / 1040 | 100.0000% | 520 / 520 (100.0000%) | 0 |
| `control` | 4 / 1040 | 0.3846% | 0 / 520 (0.0000%) | 0 |

## Paired comparison (rewritten minus control, question level)

| Comparator | Wins | Losses | Net | Delta Acc |
| --- | ---: | ---: | ---: | ---: |
| `baseline` | 1036 | 0 | +1036 | +99.6154% |
| `control` | 1036 | 0 | +1036 | +99.6154% |

## Per seed

| Seed | Scenes | OOV | Trunc | Calls | Baseline | Rewritten | Control | RW vs Base (W/L) | RW vs Ctrl (W/L) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 260 | 1560 | 0 | 7 | 0.1923% | 100.0000% | 0.1923% | 519/0 | 519/0 |
| 1 | 260 | 3120 | 0 | 7 | 0.5769% | 100.0000% | 0.5769% | 517/0 | 517/0 |

## By axis (pooled across seeds 0, 1)

| Axis | Scenes | Baseline | Rewritten | Control |
| --- | ---: | ---: | ---: | ---: |
| `left` | 264 | 0.0000% | 100.0000% | 0.0000% |
| `top` | 256 | 0.7812% | 100.0000% | 0.7812% |

## By surface order (pooled across seeds 0, 1)

| Surface Order | Scenes | Baseline | Rewritten | Control |
| ---: | ---: | ---: | ---: | ---: |
| `0` | 260 | 0.1923% | 100.0000% | 0.5769% |
| `1` | 260 | 0.5769% | 100.0000% | 0.1923% |

## Limits

- Diagnostic on a reused subset (wording 4, seeds 0 and 1) selected after seeing J167 failures.
- The explicit text rewrite provides syntax; this is not a claim of a learned fix or generalization.
- No recipe, gold, side labels, order, or old scores are used as prediction inputs.
