# J111 Checked Reads (Verify External Reads on Demand)

Wraps J100's 83 clean anonymous bidirectional links (166 directed keys) with `InverseCheckedLookup`: every hit is checked by fetching its learned inverse and comparing normalized results before the J106 blind reader sees the fact.

## Clean Benchmark (330 external requests)
| Arm | Total | Correct | Abstain | Wrong | Reader calls | Verify calls | Total calls | Facts | Bad inter | Visuals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| clean_checked | 330 | 240 | 90 | 0 | 616 | 323 | 939 | 323 | 0 | True |

- Exact answer match vs J106 clean: `True` (mismatches: `0`)
- Text digest match vs J106 clean: `True` (diffs: `0`)
- Tile digest match vs J106 clean: `True` (diffs: `0`)
- J106 clean store calls: `616` (checked total: `939`)

## Stress Benchmark (166 single-key cyclic faults, direct 1-hop requests)
| Arm | Total | Correct | Abstain | Bad final | Bad inter cases | Bad fact cases | Reader calls | Verify calls | Total calls | Facts | Visuals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| stress_checked | 166 | 0 | 166 | 0 | 0 | 0 | 332 | 166 | 498 | 0 | True |
| stress_raw | 166 | 0 | 0 | 166 | 166 | 166 | 205 | 0 | 205 | 166 | True |

## Gates
- `exact_match_j106_clean`: `True`
- `clean_le_1000_calls`: `True`
- `checked_zero_wrong_or_bad_intermediate`: `True`
- `checked_all_166_faults_abstain`: `True`
- `raw_ge_150_bad_fact_cases`: `True`
- `visuals_complete_ordered_all`: `True`
- `passed`: `True`

## Disclosure
Fixed 4-action hub-and-leaf topology with prefiltered J100 anonymous evidence (83 bidirectional links / 166 directed keys). Stress tests direct 1-hop queries under single-key one-sided corruption only; no guarantee about coherent two-sided substitutions or ground-truth correctness.
