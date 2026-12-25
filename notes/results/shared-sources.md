# J105 Shared Sources (Cross-Action Reverse Competition)

Tests whether expanding reverse strict top-1 competition to the union of surviving source names across both opaque forward actions prevents J103's false mutual matches after single-link deletion.

## Summary
- Deletions: `83`
- Clean opportunities: `3374`
- False opportunities: `134298`
- Primary clean retained (shared sources): `2652` / `3374`
- Control clean retained (J103 original): `2652` / `3374`
- Clean cost vs J103 control: `0`
- Primary false retained (shared sources): `2` / `134298`
- Control false retained (J103 original): `3` / `134298`
- Order invariant: `True`
- Full static coverage: `True`
- JSON size: `113165` bytes

## By Action
- Action `1`: deletions `44`, clean opp `1892`, false opp `79464`, primary clean/false `1892/0`, control clean/false `1892/0`, missing/ambiguous `0/0`
- Action `2`: deletions `39`, clean opp `1482`, false opp `54834`, primary clean/false `760/2`, control clean/false `760/3`, missing/ambiguous `0/0`

## Gates
- `primary_zero_false_retained`: `False`
- `primary_clean_ge_2400`: `True`
- `order_invariant`: `True`
- `full_static_coverage`: `True`
- `j103_baseline_reproduced`: `True`
- `passed`: `False`

## Limitations
Known development pool; simulated post-selection single-link deletion and within-action destination swaps; clean reference is J98 outer_veto (not ground-truth facts); no generalization or live claim.
