# J164-packed-facts

Replaces the opaque factual table with an immutable 524-byte payload
(`131` rows x `4` bytes, little-endian `uint32` per opaque entity ID,
including two all-absent rows `129` and `130`). Action `a` is stored at
bit shift `8 * a` (`0..128` destination ID, `254` withheld, `255` absent).
Fetches one word via `struct.unpack_from` on first source access per
request and caches that word only within the request.

## Results

- Result: **PASS**
- Factual payload size (factual table only, not total system size): **524** bytes / **524** slots per seed
- ID-158 word reads: **509** (nonzero 446, all-absent 63)
- ID-159 word reads: **509** (nonzero 446, all-absent 63)
- vs J163 (index+backing): ID-158 delta **-485** (imp 229 / tie 101 / reg 0); ID-159 delta **-485** (imp 229 / tie 101 / reg 0)
- vs ordinary `full` baseline: ID-158 delta **-1163** (imp 271 / tie 59 / reg 0); ID-159 delta **-1163** (imp 271 / tie 59 / reg 0)
- Cache checks (separate): ID-158 1672 (hits 1163, misses 509), ID-159 1672 (hits 1163, misses 509)
- Setup (separate): ID-158 scanned 166 keys (128 hits, 38 withheld, 358 absent slots); ID-159 scanned 166 keys (128 hits, 38 withheld, 358 absent slots)
- Goal reads (separate): ID-158 **1300**, ID-159 **1300**
- J163 parity mismatches (row/goal/logical): ID-158 0/0/0, ID-159 0/0/0
- JSON report size: **134212** bytes (limit 800000)

## Disclosures

- Fixed trusted store only (J91 seeds 23/25/31, shuffle 96, 330 J107 requests); no tuning, no training, no network access.
- Four-byte factual payload size only, not total system size.
- Counts API word reads only; no hardware cache, latency, or bandwidth claims.
- Temporary snapshot only; `.data` opened read-only.
