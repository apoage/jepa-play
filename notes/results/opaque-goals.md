# J161-opaque-goals

Encodes BOTH `source` and `exemplar` to opaque `gid` tokens (with distinct
reserved absent IDs for missing source vs missing exemplar) before live
external navigation. Reuses ONE read-only all-opaque factual table per seed
(permutations 158 and 159), an immutable opaque goal map, opaque-only presence
keys, and an opaque-only veto set. The external goal adapter holds no name
dictionary, no exemplar spelling, and returns opaque tokens including back-links
(no input echo special case).

## Results

- Result: **PASS**
- Vocabulary size: **129**
- Distinct reserved absent IDs: source **129**, exemplar **130**
- Static table keys (per seed): **166** / **166**
- Single unchanged table per seed: **True**
- Full vs J160 mismatches: **0** / 330
- Full vs ID-158 row mismatches: **0** / 330
- Full vs ID-159 row mismatches: **0** / 330
- ID-158 score: **130** correct (**29** two-step), **200** abstain, **0** wrong, **0** wrong facts
- ID-159 score: **130** correct (**29** two-step), **200** abstain, **0** wrong, **0** wrong facts
- Opaque raw sources, destinations, and answers verified: **True**
- No aliases in decoded outputs: **True**
- Inverted controls (seed 158): **292** eligible, **292** conflicts flagged, **292** abstain, **0** wrong, **0** wrong facts
- Visuals complete: **True**
- One membership check per probe: **True**
- JSON report size: **228196** bytes (limit 800000)

## Diagnostics (Normalized External Goal Traces)

- Trace diffs vs full (ID-158): **156** / 330
- Trace diffs vs full (ID-159): **156** / 330
- Trace diffs between seeds (158 vs 159): **0** / 330
- Raw reads: full **1300**, ID-158 **1300** (delta 0), ID-159 **1300** (delta 0)

## Disclosures

- Fixed trusted store only (J91 seeds 23/25/31, shuffle 96, 330 J107 requests); no tuning, no training, no network access.
- Pre-call input encoder maps both `source` and `exemplar` spellings to `gid` tokens (with distinct reserved absent IDs outside the map for missing source vs missing exemplar).
- Local menu and guards use unchanged `live_role_guard.run_live_role_guarded_demo`.
- Post-call decoder maps opaque tokens back to snapshot spellings (input spelling allowed for echoed inputs only). No latency claim is made.
- External names matching `gid` followed by digits are reserved and rejected.
