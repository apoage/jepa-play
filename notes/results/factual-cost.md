# J162-factual-cost

Counts actual factual `table.get` calls via a transparent read-only wrapper
(`TracingFactualTable`) around each shared immutable factual table while
reusing unchanged J161 live `full` and opaque (`158`, `159`) policies on all
330 cold no-reply J107 requests.

## Results

- Result: **PASS**
- Full factual gets: **1672** (hits 434, misses 1187, withheld 51, repeats 0, unique 610)
- ID-158 factual gets: **1672** (delta 0, hits 434, misses 1187, withheld 51, repeats 0, unique 610)
- ID-159 factual gets: **1672** (delta 0, hits 434, misses 1187, withheld 51, repeats 0, unique 610)
- Ordered factual diffs vs full: ID-158 **66**, ID-159 **66**, 159 vs 158 **0**
- Multiset factual diffs vs full: ID-158 **0**, ID-159 **0**, 159 vs 158 **0**
- Requests increased / decreased vs full: ID-158 **0** / **0**, ID-159 **0** / **0**
- Goal reads (separate): full **1300**, ID-158 **1300**, ID-159 **1300**
- J161 row parity mismatches: full **0**, ID-158 **0**, ID-159 **0**
- J161 goal trace parity mismatches: full **0**, ID-158 **0**, ID-159 **0**
- JSON report size: **135132** bytes (limit 800000)

Repeats count duplicate action and source keys within a single request. Unique keys span the whole group.

| Arm | Outcome | Gets | Hits | Misses | Withheld | Repeats | Unique |
|---|---|---:|---:|---:|---:|---:|---:|
| full | correct | 1055 | 318 | 737 | 0 | 0 | 347 |
| full | abstain | 617 | 116 | 450 | 51 | 0 | 328 |
| id_158 | correct | 1055 | 318 | 737 | 0 | 0 | 347 |
| id_158 | abstain | 617 | 116 | 450 | 51 | 0 | 328 |
| id_159 | correct | 1055 | 318 | 737 | 0 | 0 | 347 |
| id_159 | abstain | 617 | 116 | 450 | 51 | 0 | 328 |

## Disclosures

- Fixed trusted store only (J91 seeds 23/25/31, shuffle 96, 330 J107 requests); no tuning, no training, no network access.
- No timing or latency claims.
- Temporary snapshot only; `.data` opened read-only.
