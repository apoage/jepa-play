# J163-action-index

Avoids absent factual backing reads by reading one immutable per-entity
action bitmask per distinct opaque source per request (no cross-request
cache). Built from actual opaque table keys including withheld entries.
Reuses unchanged J162 live `full` and opaque (`158`, `159`) policies on all
330 cold no-reply J107 requests.

## Results

- Result: **PASS**
- Baseline `full` factual gets: **1672** (hits 434, misses 1187, withheld 51)
- ID-158 physical reads: **994** (delta **-678**, index 509 [nonzero 446, zero 63], backing 485 [hits 434, misses 0, withheld 51])
- ID-159 physical reads: **994** (delta **-678**, index 509 [nonzero 446, zero 63], backing 485 [hits 434, misses 0, withheld 51])
- Requests increased / decreased / equal vs full: ID-158 **43** / **244** / **43**, ID-159 **43** / **244** / **43**
- Cache checks (separate): ID-158 1672 (hits 1163, misses 509), ID-159 1672 (hits 1163, misses 509)
- Construction (separate): ID-158 scanned 166 keys -> 129 entities; ID-159 scanned 166 keys -> 129 entities
- Goal reads (separate): full **1300**, ID-158 **1300**, ID-159 **1300**
- J162 parity mismatches (row/goal/logical): full 0/0/0, ID-158 0/0/0, ID-159 0/0/0
- JSON report size: **149211** bytes (limit 800000)

## Disclosures

- Fixed trusted store only (J91 seeds 23/25/31, shuffle 96, 330 J107 requests); no tuning, no training, no network access.
- No timing or latency claims.
- Temporary snapshot only; `.data` opened read-only.
