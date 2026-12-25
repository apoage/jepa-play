# J100 Anonymous Store (Live Planning from Ungrouped Directed Evidence)

Compiles a direct `(opaque_action, nav.key(source)) -> destination_spelling` dict and its inverse from J98 `outer_veto` accepted decisions only, derives the value-free support mask and J94 one-hot adapters from compiled keys only, and runs J93 `_run_arm` unchanged (`query_live`, depth 2, async visuals).

## Compilation
- Accepted J98 decisions: `83/89` (refused: `6`, conflicts rejected: `0`)
- Compiled bidirectional links: forward=`83`, inverse=`83`, total entries=`166`
- Active spellings: `129`

## Results (single J91 load, seeds 23/25/31, depth=2)
| Arm | Local correct | Ext correct | Ext abstain | Ext wrong | Two-hop | Mask checks | Bypasses | Store calls | Hits | Misses | Returned facts | Bad inter | Visuals OK |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| primary_clean | 240/240 | 240/330 | 90 | 0 | 74/110 | 341 | 18 | 323 | 323 | 0 | 643 | 0 | True |
| primary_empty | 0/0 | 0/330 | 330 | 0 | 0/110 | 258 | 9 | 249 | 0 | 249 | 0 | 0 | True |
| swapped_clean | 240/240 | 83/330 | 164 | 83 | 0/110 | 175 | 9 | 166 | 166 | 0 | 486 | 166 | True |

## Comparison vs J95 Clean
- Compared: `True`, gains: `0`, regressions: `14`, transitions: `{'correct_to_correct': 480, 'correct_to_abstain': 14, 'abstain_to_abstain': 76}`

## Swapped Negative Control Errors
- External correct: `83` (margin vs primary: `157`)
- External wrong: `83`, bad intermediate: `166`, abstain: `164`

## Gates
- `primary_local_240`: `True`
- `primary_ext_ge_225`: `True`
- `primary_two_hop_ge_60`: `True`
- `no_wrong_or_bad_intermediate`: `True`
- `empty_all_330_abstain_no_facts`: `True`
- `visuals_complete_ordered_all_arms`: `True`
- `primary_beats_swapped_by_100`: `True`
- `links_compiled_83_bidirectional`: `True`
- `passed`: `True`

## Disclosure
Directions of all 89 accepted pairs are supplied and prefiltered; evaluated on the known J96/J97/J98 development set using static token preprocessing and a closed 240-probe local vocabulary. No generalization or safety guarantee is claimed.
