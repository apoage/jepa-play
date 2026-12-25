# J159-fact-ids

Tests whether factual path traversal can defer destination spelling until
post-call display by replacing both the external goal adapter and external
factual table with opaque integer IDs (permutations 158 and 159).

## Results

- Result: **PASS**
- Vocabulary size: **129**
- Goal map keys: **166**
- Dual presence keys: **332**
- Full vs J158 mismatches: **0** / 330
- Full vs ID-158 row/trace mismatches: **0** / **0**
- Full vs ID-159 row/trace mismatches: **0** / **0**
- ID-158 score: **130** correct (**29** two-step), **200** abstain, **0** wrong, **0** wrong facts
- ID-159 score: **130** correct (**29** two-step), **200** abstain, **0** wrong, **0** wrong facts
- Opaque raw destinations verified: **True**
- No aliases in decoded outputs: **True**
- Inverted controls (seed 158): **292** eligible, **292** conflicts flagged, **292** abstain, **0** wrong, **0** wrong facts
- Visuals complete: **True**
- One membership check per probe: **True**
- JSON report size: **204025** bytes (limit 800000)

## Disclosures

- Fixed trusted store only (J91 seeds 23/25/31, shuffle 96, 330 J107 requests); no tuning, no training, no network access.
- Input source spelling is preserved on keys (normalized) and returned values (original spelling) for local suffix ordering, veto, and inverse equality.
- Destination spellings are decoded only after the live call via a snapshot spelling map; no live decoded streaming or timing claim is made.
- External names matching `gid` followed by digits are reserved and rejected.
