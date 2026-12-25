# J107 Blind Goals (Infer an Unfamiliar Goal Through the Same Lookup-Only Interface)

Uses J91 once (seeds 23/25/31) and J100's 83 clean anonymous bidirectional links as an opaque callable lookup only. External exemplars come from the same target column of the next external atlas triple cyclically (disjoint triples).

## Results
| Arm | Local | Ext | Abstain | Wrong | Two-hop | Goal supp/unsupp | Goal calls | Src calls | Follow-up | Total calls | Misses | Cache hits | Max/req | Facts | Bad inter | Visuals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| primary_clean | 240/240 | 190/330 | 140 | 0 | 57/110 | 258/72 | 876 | 416 | 63 | 1355 | 844 | 196 | 7 | 573 | 0 | True |
| primary_empty | 0/0 | 0/330 | 330 | 0 | 0/110 | 0/330 | 1320 | 0 | 0 | 1320 | 1320 | 0 | 4 | 0 | 0 | True |
| exhaustive_clean | 240/240 | 190/330 | 140 | 0 | 57/110 | 258/72 | 1320 | 1320 | 63 | 2703 | 1982 | 202 | 9 | 573 | 0 | True |
| exhaustive_empty | 0/0 | 0/330 | 330 | 0 | 0/110 | 0/330 | 1320 | 1320 | 0 | 2640 | 2640 | 0 | 8 | 0 | 0 | True |

## Comparison vs J106 Clean and Exhaustive Control
- Exact answer match vs J106 clean (where supported): `True` (checked: `258`, mismatches: `0`)
- Answer loss vs familiar goals (J106): `50` (`240` -> `190`)
- Calls: primary=`1355`, exhaustive=`2703` (savings: `49.87%`)
- Extra calls vs J106 clean (`616`): `739`

## Gates
- `exact_answers_vs_j106_where_supported`: `True`
- `unsupported_abstain_zero_source_probes`: `True`
- `external_ge_170_two_hop_ge_40`: `True`
- `no_wrong_or_bad_intermediate`: `True`
- `all_empty_abstain_no_facts`: `True`
- `visuals_complete_ordered_all_arms`: `True`
- `primary_le_7_calls_per_ext`: `True`
- `primary_ge_25pct_fewer_calls_vs_exhaustive`: `True`
- `passed`: `True`

## Disclosure
Fixed 4-action hub-and-leaf topology with prefiltered known J100 anonymous evidence (83 bidirectional links). No corruption test or generalization claim is made. Blind goals eliminate the familiar exemplar assumption by probing the unfamiliar exemplar first.
