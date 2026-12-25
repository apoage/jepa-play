# J128 pair-gain

Status: **FAIL**

## Metrics
- Clean mismatches vs J126: 0
- Clean unfiltered: completed 190/330, wrong answers 0, wrong facts 0, calls 3407
- Clean filtered (pair-gain): retained 128/190 (lost 62), missing 202, explicit conflict 0, wrong answers 0, wrong facts 0, calls 2871
- Paired vs J127: J128 128/190 vs J127 128/190 (gained 4, lost 4, net +0)
- Swap filtered (pair-gain): 190 swaps, wrong answers 0, wrong facts 0, missing 190, explicit conflict 0, calls 1688
- All 1687 J102 transpositions (filter alone): 10/3374 false links retained (9 swaps), 276 unrelated losses (247 swaps)
- Compilation cost (separate from physical calls): clean filter checked 1687 pairs (64/83 fwd links accepted); swap filter checked 320530 pairs; all-transpositions checked 2845969 pairs
- JSON size: 166924 bytes

## Gates
- `exact_clean_vs_j126`: PASS
- `zero_false_links_on_1687_swaps`: FAIL
- `filtered_zero_wrong_clean_and_swap`: PASS
- `filtered_complete_ordered_visuals`: PASS
- `filtered_clean_retained_ge_140`: FAIL

## Limitations
- Fixed topology; prefiltered evidence; single partner per live request.
- Uses external frozen J97 static name embeddings (scoring cost reported separately).
- No unseen-entity or shrinking-pool claims.
