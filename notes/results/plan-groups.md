# J215-plan-groups

Eight possible situations normally take three yes/no answers to distinguish. When several predict the same plan, the tree only needs to identify their group. Each question asks whether the hidden situation belongs to a list of positions.

Across 1,536 situations, the tree used 3,991 answers instead of 4,608. It sent 9,672 position entries. All chosen plans matched full identification, including one that missed the goal. In 44 situations the tree needed a fourth answer. The second input repeats the same cases.

ES means splitting the remaining positions in half until all predict one plan. Sorted ES first orders positions by plan ID. Passing requires valid paths, identical plans, at least 98% goal success, at most 2.80 answers on average and a saving of at least 0.15 over unsorted ES in every world.

Handcoded binary Huffman query tree over predicted nearest-plan groups on frozen J213 honest predictions. Deterministic coding gain only; no learned questioning model.

- Overall PASS (all inputs, all seeds): **PASS**
- Stronger (>=0.05 fewer vs sorted early stop, all seeds): **PASS**

| Input | Seed | Match ID | Success | Maj (0b) | Primary | Unsorted ES | Sorted ES | Save vs U | Save vs S | MaxD | >3 | Pos sent | PASS | Stronger |
|-------|-----:|:---:|---------|----------|---------|-------------|-----------|-----------|-----------|-----:|---:|---------:|:---:|:---:|
| fresh_stops | 232 | YES | 100.00% (512) | 27.15% (139) | 2.5879 | 2.9336 | 2.7812 | 0.3457 | 0.1934 | 4 | 16 | 3204 | PASS | PASS |
| fresh_stops | 233 | YES | 99.80% (511) | 26.37% (135) | 2.6289 | 2.9453 | 2.7812 | 0.3164 | 0.1523 | 4 | 14 | 3251 | PASS | PASS |
| fresh_stops | 234 | YES | 100.00% (512) | 27.54% (141) | 2.5781 | 2.9375 | 2.7812 | 0.3594 | 0.2031 | 4 | 14 | 3217 | PASS | PASS |
| fresh_stops_repeat | 232 | YES | 100.00% (512) | 27.15% (139) | 2.5879 | 2.9336 | 2.7812 | 0.3457 | 0.1934 | 4 | 16 | 3204 | PASS | PASS |
| fresh_stops_repeat | 233 | YES | 99.80% (511) | 26.37% (135) | 2.6289 | 2.9453 | 2.7812 | 0.3164 | 0.1523 | 4 | 14 | 3251 | PASS | PASS |
| fresh_stops_repeat | 234 | YES | 100.00% (512) | 27.54% (141) | 2.5781 | 2.9375 | 2.7812 | 0.3594 | 0.2031 | 4 | 14 | 3217 | PASS | PASS |

## Input SHA-256

- `fresh_stops`: `87e63db22d502a1fe95a6226d0b8c998570dd6bb3aaa45f5c5ca77ca37a6978e`
- `fresh_stops_repeat`: `87e63db22d502a1fe95a6226d0b8c998570dd6bb3aaa45f5c5ca77ca37a6978e`

## Scope & Limitations

- Deterministic coding gain only; all 8 hypotheses and membership API supplied.
- Counts trusted reply bits only; query payload (positions sent) is not free in reality.
- No worst-case claim (paths can exceed 3 bits).
- No semantic retrieval, learned question generation, or safety claim.
