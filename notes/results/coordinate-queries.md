# J216-coordinate-queries

The planner can ask for one bit of an observed start or goal coordinate. Dynamic programming minimizes the expected number of questions until all remaining situations predict the same plan. Greedy chooses the most even split each time.

Across 1,536 situations, the optimal tree asked 4,029 questions against 4,512 for greedy. All plan choices were preserved and 1,535 goals were reached. Ten paths took four questions. J215 asked 3,991 questions, but each used a longer message under the bitmap encoding below. The repeat adds no new cases.

Each seed must resolve every case, preserve every plan, reach at least 98% of goals, average at most 2.90 questions, save at least 0.10 questions over greedy and use fewer modeled bits than the J215 bitmap.

Frozen CPU diagnostic replacing J215 local position lists with fixed-width queries (`q in 0..31`, bit `q%8` of field `q//8` over observed clean 8-bit bins `start_x, start_y, goal_x, goal_y`). No learning, no GPU, no pooling.

- Overall PASS (all inputs, all seeds): **PASS**

| Input | Seed | Resolved | Exact ID | Success | Primary Q | Greedy Q | Save vs G | J215 Q | Primary bits | Greedy bits | J215 bits | Direct 3b | MaxD (P/G) | >3 (P/G) | PASS |
|-------|-----:|---------:|---------:|---------|----------:|---------:|----------:|-------:|-------------:|------------:|----------:|----------:|-----------:|---------:|:---:|
| fresh_stops | 232 | 512/512 | 512/512 | 100.00% (512) | 2.619 | 2.945 | +0.326 | 2.588 | 15.71 | 17.67 | 23.29 | 3.00 | 3/3 | 0/0 | PASS |
| fresh_stops | 233 | 512/512 | 512/512 | 99.80% (511) | 2.650 | 2.930 | +0.279 | 2.629 | 15.90 | 17.58 | 23.66 | 3.00 | 4/3 | 4/0 | PASS |
| fresh_stops | 234 | 512/512 | 512/512 | 100.00% (512) | 2.600 | 2.938 | +0.338 | 2.578 | 15.60 | 17.62 | 23.20 | 3.00 | 4/3 | 6/0 | PASS |
| fresh_stops_repeat | 232 | 512/512 | 512/512 | 100.00% (512) | 2.619 | 2.945 | +0.326 | 2.588 | 15.71 | 17.67 | 23.29 | 3.00 | 3/3 | 0/0 | PASS |
| fresh_stops_repeat | 233 | 512/512 | 512/512 | 99.80% (511) | 2.650 | 2.930 | +0.279 | 2.629 | 15.90 | 17.58 | 23.66 | 3.00 | 4/3 | 4/0 | PASS |
| fresh_stops_repeat | 234 | 512/512 | 512/512 | 100.00% (512) | 2.600 | 2.938 | +0.338 | 2.578 | 15.60 | 17.62 | 23.20 | 3.00 | 4/3 | 6/0 | PASS |

## Scope & Limitations

- Idealized transport costs exclude framing and supplying candidate hypotheses; no general network-efficiency claim.
- Primary/greedy count 6 bits per question (5-bit index + 1-bit reply). J215 counts 9 bits per question (8-bit position bitmap + 1-bit reply). Direct ID descriptive cost is 3 bits when shared ordering and direct ID disclosure are available.
- Answering service sees only the hidden situation's observed four bins; builder sees only the eight observed bin tuples and eight nearest-plan predictions.
- Frozen diagnostic only. No learned query or semantic transfer claim.
