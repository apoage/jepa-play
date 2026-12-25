# J112 Checked Paths (Audit Both Steps of a Damaged Plan)

Audits all 74 two-hop paths (`(1, 2)` and `(2, 1)`) where both edges exist in J100's clean 83-link anonymous store, comparing `clean_checked` plus 4 single-key fault worlds (`hop1_fwd`, `hop1_back`, `hop2_fwd`, `hop2_back`) run both `raw` and `checked` with J111 `InverseCheckedLookup`.

## Clean Benchmark (74 two-hop paths)
| Arm | Total | Correct | Abstain | Wrong | Reader calls | Verify calls | Total calls | Facts | Bad inter | Visuals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| clean_checked | 74 | 74 | 0 | 0 | 222 | 148 | 370 | 148 | 0 | True |

- Exact answer match vs J106 clean: `True` (mismatches: `0`)
- Text digest match vs J106 clean: `True` (diffs: `0`)
- Tile digest match vs J106 clean: `True` (diffs: `0`)
- J106 clean store calls: `222` (checked total: `370`)

## Stress Benchmark (296 single-key cyclic faults across 74 paths)
| Arm | Kind | Total | Correct | Abstain | Bad final | Bad inter | Bad fact cases | Reader calls | Verify calls | Total calls | Facts | Visuals |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| stress_checked | all | 296 | 0 | 296 | 0 | 0 | 0 | 740 | 444 | 1184 | 148 | True |
| stress_checked | hop1_fwd | 74 | 0 | 74 | 0 | 0 | 0 | 148 | 74 | 222 | 0 | True |
| stress_checked | hop1_back | 74 | 0 | 74 | 0 | 0 | 0 | 148 | 74 | 222 | 0 | True |
| stress_checked | hop2_fwd | 74 | 0 | 74 | 0 | 0 | 0 | 222 | 148 | 370 | 74 | True |
| stress_checked | hop2_back | 74 | 0 | 74 | 0 | 0 | 0 | 222 | 148 | 370 | 74 | True |
| stress_raw | all | 296 | 148 | 7 | 141 | 148 | 148 | 888 | 0 | 888 | 585 | True |
| stress_raw | hop1_fwd | 74 | 0 | 7 | 67 | 74 | 74 | 222 | 0 | 222 | 141 | True |
| stress_raw | hop1_back | 74 | 74 | 0 | 0 | 0 | 0 | 222 | 0 | 222 | 148 | True |
| stress_raw | hop2_fwd | 74 | 0 | 0 | 74 | 74 | 74 | 222 | 0 | 222 | 148 | True |
| stress_raw | hop2_back | 74 | 74 | 0 | 0 | 0 | 0 | 222 | 0 | 222 | 148 | True |

## Gates
- `exact_match_j106_clean`: `True`
- `checked_all_296_faults_abstain`: `True`
- `checked_hop1_zero_facts`: `True`
- `checked_hop2_exact_first_fact`: `True`
- `raw_fwd_all_148_bad_fact`: `True`
- `raw_back_all_148_correct`: `True`
- `visuals_complete_ordered_all`: `True`
- `passed`: `True`

## Disclosure
Fixed 4-action hub-and-leaf topology with prefiltered J100 anonymous evidence (83 bidirectional links / 166 directed keys). Tests 74 two-hop paths under single directed key corruption only; no guarantee about coherent substitutions or ground-truth correctness.
