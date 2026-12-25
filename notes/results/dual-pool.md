# J104 Dual Pool (Alternate Tokenizations Veto)

Tests whether intersecting mutual strict top-1 coherence across `multitoken.pool(multi=False)` (first view) and `multitoken.pool(multi=True)` (alternate view) eliminates the false matches observed in J103 after deleting one whole accepted link, without any pre-deletion inventory.

## Summary
- Deletions: `83`
- Clean opportunities: `3374`
- False opportunities: `134298`
- First-only (J103 baseline) clean/false: `2652` / `3`
- Alternate-only (`multi=True`) clean/false: `1419` / `115`
- Primary (intersection) clean/false: `1419` / `0`
- First view reproduces J103 baseline: `True`
- Full static coverage: `True`
- Order invariant: `True`
- JSON size: `108308` bytes

## By Action
- Action `1`: deletions `44`, clean opp `1892`, false opp `79464`, first `1892/0`, alt `1419/0`, primary `1419/0`
- Action `2`: deletions `39`, clean opp `1482`, false opp `54834`, first `760/3`, alt `0/115`, primary `0/0`

## Gates
- `primary_zero_false_retained`: `True`
- `primary_clean_retained_ge_2400`: `False`
- `order_invariant`: `True`
- `full_static_coverage`: `True`
- `first_view_reproduces_j103`: `True`
- `passed`: `False`

## Limitations
Shared frozen token table between first and alternate views; known development pool; simulated post-selection single-link deletion and within-action destination swaps; clean reference is J98 outer_veto (not ground-truth facts); no generalization or live claim.
