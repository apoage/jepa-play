# J108 Goal Clarification (Ask for One More Example Only When the Goal Is Unknown)

Uses J91 once (seeds 23/25/31) and J100's 83 clean anonymous bidirectional links as an opaque callable lookup only. Uses the unchanged J107 primary request and asks a zero-argument callback once only when inferred goal is absent after four goal misses. Simulated responder returns the +2 cyclic atlas triple same target column.

## Results
| Arm | Local | Ext | Abstain | Wrong | Two-hop | Callbacks | Retries | Retry supp/ok | Goal calls (miss) | Src calls (miss) | Follow-up | Total calls | Facts | Bad inter | Visuals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| primary_clean | 240/240 | 228/330 | 102 | 0 | 69/110 | 72 | 72 | 54/38 | 1080 (768) | 503 (268) | 76 | 1659 | 624 | 0 | True |
| declined_clean | 240/240 | 190/330 | 140 | 0 | 57/110 | 72 | 0 | 0/0 | 876 (618) | 416 (220) | 63 | 1355 | 573 | 0 | True |
| empty_responding | 0/0 | 0/330 | 330 | 0 | 0/110 | 330 | 330 | 0/0 | 2640 (2640) | 0 (0) | 0 | 2640 | 0 | 0 | True |

## Comparison vs J107 and J106
- Recovered answers vs J107: `38` (`190` -> `228`)
- Remaining gap vs J106: `12` (`240` familiar-goal baseline)
- Supported-goal outputs unchanged vs J107 (answer, text digest, tile digest): `True` (checked: `258`, mismatches: `0`)
- Declined control reproduces J107 answers: `True` (mismatches: `0`)
- Calls including first attempts: primary=`1659`, J107=`1355`, J106=`616`

## Gates
- `primary_ge_220_two_hop_ge_60`: `True`
- `no_wrong_or_bad_intermediate`: `True`
- `exact_72_callbacks_only_unsupported`: `True`
- `no_changes_to_supported_vs_j107`: `True`
- `declined_reproduces_j107`: `True`
- `empty_330_refuse_zero_facts`: `True`
- `visuals_complete_ordered_all_arms`: `True`
- `primary_calls_le_1800`: `True`
- `passed`: `True`

## Disclosure
Fixed 4-action hub-and-leaf topology with simulated cooperative same-role +2 cyclic exemplar responder and prefiltered known J100 anonymous evidence (83 bidirectional links). Callback is a programmatic request for a second example with no natural language claim. No corruption test or generalization claim is made.
