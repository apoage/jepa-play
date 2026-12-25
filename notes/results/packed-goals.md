# J165-packed-goals

Replaces only the external raw goal adapter with a separate immutable
524-byte payload (`131` rows x `4` bytes, little-endian `uint32` per opaque
entity ID, including two all-absent rows `129` and `130`). Action `a` is
stored at bit shift `8 * a` (`0..128` destination ID, `255` absent, no `254`).
J164 packed factual table, opaque role veto, and independent factual
presence keys remain unchanged.

## Results

- Result: **PASS**
- Raw goal payload size (goal payload only, not total system size): **524** bytes / **524** slots per seed
- Factual payload size (separate, unchanged from J164): **524** bytes / **524** slots per seed
- ID-158 goal word reads: **512** (nonzero 440, all-absent 72) vs J164 goal probes **1300** (delta **-788**, imp 292 / tie 38 / reg 0)
- ID-159 goal word reads: **512** (nonzero 440, all-absent 72) vs J164 goal probes **1300** (delta **-788**, imp 292 / tie 38 / reg 0)
- Goal cache checks (separate): ID-158 1300 (hits 788, misses 512), ID-159 1300 (hits 788, misses 512)
- Goal membership checks (separate): ID-158 1300, ID-159 1300
- Factual word reads (separate, unchanged): ID-158 **509**, ID-159 **509**
- Goal setup (separate): ID-158 scanned 166 keys (166 hits, 358 absent slots); ID-159 scanned 166 keys (166 hits, 358 absent slots)
- Inverted negative control (seed 158): **292** eligible, **292** `goal_index_conflict`, **292** abstain, **292** one-segment, **292** zero-fact
- J164 parity mismatches (row/goal/logical/fact_words): ID-158 0/0/0/0, ID-159 0/0/0/0
- JSON report size: **249982** bytes (limit 800000)

## Disclosures

- Fixed trusted store only (J91 seeds 23/25/31, shuffle 96, 330 J107 requests); no tuning, no training, no network access.
- Two 524-byte payloads only (goal and factual), not total system size.
- Counts API word reads only; no hardware cache, latency, or bandwidth claims.
- Temporary snapshot only; `.data` opened read-only.
