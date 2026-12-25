# J109 Source Witness (Suppress Pointless Clarification When No Source Is Reachable)

Uses J91 once (seeds 23/25/31) and J100's 83 clean anonymous bidirectional links as an opaque callable lookup only. On four goal misses in J107 primary, probes source actions ascending opaque ID until first hit or exhaustion (no emission of probe results) and asks the zero-argument callback once only on a witness hit. Uses request-scoped memoization across all stages including misses.

## Results
| Arm | Ext | Abstain | Wrong | Two-hop | Witness (hit) | Callbacks | Retries | Retry supp/ok | Goal (miss) | Witness calls (miss) | Src (miss) | Follow-up | Cache hits | Total calls | Facts | Bad inter | Visuals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| primary_clean | 228/330 | 102 | 0 | 69/110 | 72 (56) | 56 | 56 | 40/38 | 1042 (744) | 181 (125) | 432 (229) | 76 | 43 | 1731 | 304 | 0 | True |
| empty_responding | 0/330 | 330 | 0 | 0/110 | 330 (0) | 0 | 0 | 0/0 | 1320 (1320) | 1320 (1320) | 0 (0) | 0 | 0 | 2640 | 0 | 0 | True |

## Comparison vs J108
- Exact answers vs J108 clean: `True` (`228` -> `228`, mismatches: `0`)
- Unchanged-callback outputs identical to J108 (text/tile digests): `True` (checked: `314`, mismatches: `0`)
- Clean callbacks saved vs J108: `16` (`72` -> `56`)
- Empty callbacks saved vs J108: `330` (`330` -> `0`)
- Underlying clean calls vs J108: `1731` vs `1659` (extra: `72`)
- Underlying empty calls vs J108: `2640` vs `2640` (extra: `0`)

## Gates
- `exact_answers_vs_j108_clean`: `True`
- `no_wrong_or_bad_intermediate`: `True`
- `unchanged_outputs_match_j108`: `True`
- `fewer_clean_callbacks_than_72`: `True`
- `empty_zero_callbacks_330_refused`: `True`
- `visuals_complete_ordered_all_arms`: `True`
- `clean_calls_le_1850`: `True`
- `empty_calls_le_2640`: `True`
- `passed`: `True`

## Disclosure
Fixed 4-action hub-and-leaf topology with simulated cooperative same-role +2 cyclic exemplar responder and prefiltered known J100 anonymous evidence (83 bidirectional links). A source witness miss cannot distinguish an empty store from an unsupported source. No corruption test or generalization claim is made.
