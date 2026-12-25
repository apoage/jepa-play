# J106 Blind Reads (Form External Reads Without a Source Directory)

Uses J91 once (seeds 23/25/31) and J100's 83 clean anonymous bidirectional links as an opaque callable lookup only. Precomputes depth-2 latent plans per goal ordered by `(length, action_tuple, state_id)` and probes first actions until a hit.

## Results
| Arm | Local | Ext | Abstain | Wrong | Two-hop | Probe calls | Follow-up | Total calls | Misses | Cache hits | Max/req | Facts | Bad inter | Visuals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| primary_clean | 240/240 | 240/330 | 90 | 0 | 74/110 | 533 | 83 | 616 | 293 | 249 | 3 | 643 | 0 | True |
| primary_empty | 0/0 | 0/330 | 330 | 0 | 0/110 | 660 | 0 | 660 | 660 | 0 | 2 | 0 | 0 | True |
| exhaustive_clean | 240/240 | 240/330 | 90 | 0 | 74/110 | 1320 | 83 | 1403 | 997 | 258 | 5 | 643 | 0 | True |
| exhaustive_empty | 0/0 | 0/330 | 330 | 0 | 0/110 | 1320 | 0 | 1320 | 1320 | 0 | 4 | 0 | 0 | True |

## Comparison vs J100 Clean and Exhaustive Control
- Exact answer match vs J100 clean: `True` (mismatches: `0`)
- Text digest diffs vs J100 clean: `9` (abstention digest diffs: `9`, tile digest diffs: `0`)
- Calls: primary=`616`, exhaustive=`1403` (savings: `56.09%`)
- J100 directory baseline: store_calls=`323`, mask_checks=`341`, extra calls vs J100=`293`

## Gates
- `exact_answers_vs_j100_clean`: `True`
- `local_240_zero_ext_calls`: `True`
- `external_240_two_hop_74`: `True`
- `no_wrong_or_bad_intermediate`: `True`
- `all_empty_abstain_no_facts`: `True`
- `visuals_complete_ordered_all_arms`: `True`
- `primary_le_3_calls_per_ext`: `True`
- `primary_ge_40pct_fewer_calls_vs_exhaustive`: `True`
- `passed`: `True`

## Disclosure
Fixed 4-action hub-and-leaf topology with prefiltered known J100 anonymous evidence (83 bidirectional links). No corruption test or generalization claim is made. Blind reads eliminate the external support-mask/adapter directory at the cost of extra probe lookups.
