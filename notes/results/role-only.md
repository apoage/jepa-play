# J129 role-only

Status: **PASS**

## Metrics
- Clean goal mismatches vs J126: 0
- Filtered link IDs match J127: True
- J102 transpositions: 1687 swaps, 3374 opps, 0 false kept, role_support_invariant=True
- Clean role-only: retained 144/190 (lost 46), missing 186, explicit conflict 0, wrong answers 0, wrong facts 0, calls 3199 (goal 1490, factual 1709)
- Paired vs J127 clean filtered: gained 16, lost 0, kept 128, both_missing 186 (J127 retained 128/190, calls 2871)
- Swap role-only: 190 swaps, wrong answers 0, wrong facts 0, missing 190, explicit conflict 0, calls 1868 (goal 883, factual 985)
- Compilation cost (separate from physical calls): clean filter scored 3457 pairs (64/83 fwd links accepted); swap filter scored 656830 pairs total
- JSON size: 105195 bytes

## Gates
- `exact_clean_goal_vs_j126`: PASS
- `zero_false_links_on_3374_opps`: PASS
- `filtered_zero_wrong_clean_and_swap`: PASS
- `filtered_complete_ordered_visuals`: PASS
- `filtered_clean_retained_ge_140`: PASS

## Limitations
- Fixed topology; prefiltered evidence; single partner per live request.
- Uses external frozen J97 static name embeddings (scoring cost reported separately).
- No unseen-entity or shrinking-pool claims.
- Tests same-action replacements only; conflicting additions could be hidden by the filter.
