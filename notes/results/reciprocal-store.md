# J101 Reciprocal Store (Close Both Directions of a Disputed Claim)

Compilation-only experiment post-selection. Compares unmodified J100 `compile_anonymous_store` against primary `compile_reciprocal_store`, which keeps `(a, x) -> y` iff `(inverse[a], y)` returns normalized `x` in the same original compilation.

## Summary
- Accepted links: `83` (clean raw entries: `166`, clean primary entries: `166`)
- Conflict trials: `166` (`same_source` + `same_target`)
- Duplicate controls: `83` (primary unchanged: `83`, raw unchanged: `83`)
- J100 raw disputed original survivors: `166`
- J100 raw injected false direction survivors: `166` (in `166/166` trials)
- Primary disputed original survivors: `0`
- Primary injected false direction survivors: `0`
- Primary trials retaining all 164 unrelated entries with no extras: `166/166`
- Order invariant across clean, conflicts, and duplicates: `True`
- JSON size: `111613` bytes

## Gates
- `primary_clean_166_unchanged`: `True`
- `duplicates_83_unchanged`: `True`
- `conflict_disputed_and_extra_absent_both_dirs`: `True`
- `conflict_unrelated_164_retained_no_extras`: `True`
- `order_invariant`: `True`
- `j100_raw_exposes_false_direction`: `True`
- `passed`: `True`

## Limitations
Synthetic one-sided conflict injected after action selection; assumes functional one-to-one prior; isolates compilation only; no claim about coherent substitutions or truth.
