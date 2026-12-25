# J103 Shrinking Pool (One Missing Link Before Swaps)

Tests whether deleting one whole accepted link before J101 compilation creates false mutual strict top-1 matches under J102's static-name coherence filter.

## Summary
- Deletions: `83`
- Clean opportunities: `3374`
- False opportunities: `134298`
- Primary clean retained: `2652` / `3374`
- Control clean retained (frozen full-pool): `2652` / `3374`
- Primary false retained: `3` / `134298`
- Control false retained: `0` / `134298`
- Explicit swap checks matched: `83` / `83`
- Order invariant: `True`
- JSON size: `37390` bytes

## By Action
- Action `1`: deletions `44`, clean opp `1892`, false opp `79464`, primary clean/false `1892/0`, control clean/false `1892/0`, explicit swaps `44/44`
- Action `2`: deletions `39`, clean opp `1482`, false opp `54834`, primary clean/false `760/3`, control clean/false `760/0`, explicit swaps `39/39`

## Gates
- `primary_zero_false_retained`: `False`
- `primary_clean_ge_control`: `True`
- `control_zero_false_retained`: `True`
- `all_explicit_swaps_match`: `True`
- `order_invariant`: `True`
- `passed`: `False`

## Limitations
Known closed pool; simulated post-selection single-link deletion and within-action destination swaps; clean reference is J98 outer_veto (not ground-truth facts); no generalization or live claim.
