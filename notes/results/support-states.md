# J94 Support-Derived External States (Drop J31 `state_ids`)

Primary arm drops J31 per-name `state_ids` and infers external name states by intersecting J85 learned action source candidates over J93 supported actions.

## Evidence size
- Before dropping `state_ids`: `4789` bytes
- After dropping `state_ids`: `2209` bytes (saved `2580` bytes)
- Adapter keys built from accepted pair spellings: `140`
- Support state inference: `{'total_names': 140, 'inferred': 140, 'absent_abstain': 0, 'empty_abstain': 0, 'ambiguous_abstain': 0}`

## Results (single J91 load, seeds 23/25/31, depth=2)
| Arm | Local correct | Ext correct | Ext abstain | Ext wrong | Two-hop | Mask checks | Bypasses | Store calls | Hits | Misses | Returned facts | Bad inter | Visuals OK |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| control_clean | 240/240 | 245/330 | 85 | 0 | 74/110 | 409 | 78 | 331 | 331 | 0 | 651 | 0 | True |
| primary_clean | 240/240 | 254/330 | 76 | 0 | 76/110 | 369 | 26 | 343 | 343 | 0 | 663 | 0 | True |
| control_empty | 0/0 | 0/330 | 330 | 0 | 0/110 | 323 | 66 | 257 | 0 | 257 | 0 | 0 | True |
| primary_empty | 0/0 | 0/330 | 330 | 0 | 0/110 | 280 | 13 | 267 | 0 | 267 | 0 | 0 | True |

## Paired outcomes (primary vs control)
- Clean: gains=`9`, losses=`0`, control_correct_regressions=`0`, transitions=`{'correct_to_correct': 485, 'abstain_to_correct': 9, 'abstain_to_abstain': 76}`
- Empty: gains=`0`, losses=`0`, control_correct_regressions=`0`, transitions=`{'abstain_to_abstain': 330}`
- Control reproduces J93: `True`

## Gates
- `control_reproduces_j93`: `True`
- `primary_local_240_zero_ext`: `True`
- `primary_ext_ge_245`: `True`
- `primary_two_hop_ge_74`: `True`
- `no_regressions_on_control_correct`: `True`
- `empty_both_330_abstain_zero_facts`: `True`
- `zero_wrong_or_bad_intermediate`: `True`
- `unique_ordered_visuals_both`: `True`
- `passed`: `True`

## Limits & disclosure
Primary arm drops J31 per-name state_ids and replaces J92 state-based alignment with the trusted J31 global perm as adapter. Accepted pair roles are supplied to the J93 mask compiler; accepted pair spellings are used only as exact query_live adapter keys. Closed vocabulary only; no general role discovery or unseen generalization claim.
