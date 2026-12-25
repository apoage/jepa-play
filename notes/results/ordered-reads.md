# J117 Ordered Reads (Combined Suffix Ordering + Verified Unfamiliar-Goal Retrieval)

2x2 factorial on all 330 J107 external unfamiliar-goal requests (+1 cyclic atlas, cold per request), with J111 `InverseCheckedLookup` verifying every uncached hit (including goal probes) inside J107 `GoalRequestLookupCache`.

## Startup (Separate from Query Calls)
- `startup_lookups` (local hub bags): `240`
- `startup_local_estimate_calls` (local vocab suffix index): `120`
- Familiar words per inferred state: `{'0': 40, '1': 40, '2': 40}`

## Factorial Results (Physical Calls Incl. Verification)
| Arm | Goal (base+ver) | Source (base+ver) | Followup (base+ver) | Base | Verify | Total | Max/req | Correct | Abstain | Wrong | Bad inter | Visuals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| both_fixed | 1134 (876+258) | 612 (416+196) | 120 (63+57) | 1355 | 511 | 1866 | 10 | 190 | 140 | 0 | 0 | True |
| goal_only | 948 (690+258) | 612 (416+196) | 120 (63+57) | 1169 | 511 | 1680 | 9 | 190 | 140 | 0 | 0 | True |
| source_only | 1134 (876+258) | 570 (374+196) | 120 (63+57) | 1313 | 511 | 1824 | 10 | 190 | 140 | 0 | 0 | True |
| both_adaptive | 948 (690+258) | 570 (374+196) | 120 (63+57) | 1127 | 511 | 1638 | 9 | 190 | 140 | 0 | 0 | True |

- Unchecked J107 external baseline: total `1355` (goal `876`, source `416`, followup `63`)
- Savings (primary `both_adaptive`): vs `both_fixed` `228`, vs `goal_only` `42`, vs `source_only` `186`
- All arms exact parity vs J107: `True`

## Gates
- `exact_parity_all_arms_vs_j107`: `True`
- `zero_wrong_or_bad_intermediate_all_arms`: `True`
- `zero_unsupported_source_probes_all_arms`: `True`
- `visuals_complete_ordered_all_arms`: `True`
- `primary_le_1650_physical_calls`: `True`
- `primary_ge_180_fewer_than_both_fixed`: `True`
- `primary_strictly_fewer_than_single_adaptive`: `True`
- `passed`: `True`

## Disclosure
Fixed 4-action hub-and-leaf topology with prefiltered known J100 anonymous evidence (83 bidirectional links / 166 directed keys) and a local suffix spelling prior (lengths 1, 2, 3) fitted only on the 120 familiar local vocabulary words. Evaluates 330 clean J107 external unfamiliar-goal requests; no unseen performance or corruption claim.
