# J127 answer-swap

Status: **FAIL**

## Metrics
- Clean mismatches vs J126: 0
- Clean unfiltered: completed 190/330, wrong answers 0, wrong facts 0, calls 3407
- Clean filtered (J102 mutual strict top-1): retained 128/190 (lost 62), missing 202, explicit conflict 0, wrong answers 0, wrong facts 0, calls 2871
- Swap unfiltered: 190 swaps, silent wrong 190 (direct 133, two-hop 57), wrong answers 190, wrong facts 190, calls 2498
- Swap filtered (J102): 190 swaps, wrong answers 0, wrong facts 0, missing 190, explicit conflict 0, calls 1688
- Compilation cost (separate from physical calls): clean filter scored 3457 pairs (64/83 fwd links accepted); swap filter scored 656830 pairs total
- JSON size: 123983 bytes

## Gates
- `exact_clean_vs_j126`: PASS
- `unfiltered_silent_wrong_direct_ge_1`: PASS
- `unfiltered_silent_wrong_two_hop_ge_1`: PASS
- `filtered_zero_wrong_clean_and_swap`: PASS
- `filtered_complete_ordered_visuals`: PASS
- `filtered_clean_retained_ge_140`: FAIL

## Limitations
- Fixed topology; prefiltered evidence; single partner per request.
- Uses external frozen J97 static name embeddings (scoring cost reported separately).
- No unseen-entity or shrinking-pool claims.
