# J160-static-ids

Tests whether source spelling can also disappear from factual traversal by
building ONE read-only all-opaque factual table (`MappingProxyType`) per seed
(permutations 158 and 159), reusing it unchanged across all 330 requests, and
pre-encoding each request's source spelling to a `gid` token (or reserved
absent ID for unknown sources) before the live call.

## Results

- Result: **PASS**
- Vocabulary size: **129**
- Static table keys (per seed): **166** / **166**
- Single unchanged table per seed: **True**
- Full vs J159 mismatches: **0** / 330
- Full vs ID-158 row/trace mismatches: **0** / **0**
- Full vs ID-159 row/trace mismatches: **0** / **0**
- ID-158 score: **130** correct (**29** two-step), **200** abstain, **0** wrong, **0** wrong facts
- ID-159 score: **130** correct (**29** two-step), **200** abstain, **0** wrong, **0** wrong facts
- Opaque raw sources, destinations, and answers verified: **True**
- No aliases in decoded outputs: **True**
- Inverted controls (seed 158): **292** eligible, **292** conflicts flagged, **292** abstain, **0** wrong, **0** wrong facts
- Visuals complete: **True**
- One membership check per probe: **True**
- JSON report size: **203776** bytes (limit 800000)

## Disclosures

- Fixed trusted store only (J91 seeds 23/25/31, shuffle 96, 330 J107 requests); no tuning, no training, no network access.
- Retained original exemplar, J158 goal adapter, independent dual presence keys, role veto, and local lookups unchanged.
- Pre-call name encoder maps each source spelling to a `gid` token (or reserved absent ID outside the map for unknown sources).
- Post-call decoder maps opaque tokens back to snapshot spellings (input spelling allowed for echoed unknown source only). No latency or total-read equivalence claim is made.
- External names matching `gid` followed by digits are reserved and rejected.
