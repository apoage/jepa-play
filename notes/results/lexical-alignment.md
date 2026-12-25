# J95 Lexical Alignment of the Two Relation Groups

Aligns two anonymous bags of accepted spelling pairs to two topology-derived opaque hub actions using mean normalized longest-common-prefix (LCP) length after `nav.key`, without supplying `perm` or `state_ids`.

## Alignment
- Hub actions: `[1, 2]`, leaf inverses: `[0, 3]`
- Startup local lookups: `240` (bag sizes `[40, 40]`)
- External LCP scores: `[0.026578, 0.740102]`
- Local LCP scores: `[0.634315, 0.015278]`
- Reversed bag/endpoint invariance: `True`
- Primary perm: `[2, 3, 1, 0]`, opposite perm: `[1, 0, 2, 3]` (trusted scorer-only: `[2, 3, 1, 0]`)

## Results (single J91 load, seeds 23/25/31, depth=2)
| Arm | Local correct | Ext correct | Ext abstain | Ext wrong | Two-hop | Store calls | Hits | Misses | Returned facts | Bad inter | Visuals OK |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| primary_clean | 240/240 | 254/330 | 76 | 0 | 76/110 | 343 | 343 | 0 | 663 | 0 | True |
| opposite_clean | 240/240 | 89/330 | 152 | 89 | 0/110 | 178 | 178 | 0 | 498 | 178 | True |
| primary_empty | 0/0 | 0/330 | 330 | 0 | 0/110 | 267 | 0 | 267 | 0 | 0 | True |
| opposite_empty | 0/0 | 0/330 | 330 | 0 | 0/110 | 178 | 0 | 178 | 0 | 0 | True |

## Opposite-arm silent errors
- Clean external wrong: `89`
- Clean bad intermediate: `178`
- Clean external correct: `89` (margin vs primary: `165`)
- Clean external abstain: `152`

## Gates
- `primary_recovers_j31_perm`: `True`
- `alignment_invariance_ok`: `True`
- `primary_reproduces_j94`: `True`
- `primary_local_240_zero_ext`: `True`
- `primary_ext_254`: `True`
- `primary_two_hop_76`: `True`
- `primary_zero_wrong_or_bad_intermediate`: `True`
- `empty_both_330_abstain_zero_facts`: `True`
- `visuals_all_ok_both_arms`: `True`
- `primary_beats_opposite_by_100`: `True`
- `passed`: `True`

## Limits & disclosure
Primary arm aligns two supplied anonymous pair bags to two topology-derived opaque hub actions using mean normalized longest-common-prefix length (morphology prior) on a closed local vocabulary. Pair grouping and directions are supplied; no state_ids, perm, role names, atlas, queries, or gold enter alignment. No general relation discovery or unseen-vocabulary claim is made.
