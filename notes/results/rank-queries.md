# J219-rank-queries

Pairwise ranking objective with root oversampling (64 root + 64 deeper pairs/batch) on the same 8 -> 32 tanh -> 1 linear (321 param) scorer capacity as J217.

- Overall PASS (all eval seeds): **PASS**
- Competitive test (also <=0.02 above entropy each seed): **PASS**
- Frozen fingerprint matched before/after eval: **True**
- Train pairs: **2555546** (19906 root, 2535640 deeper), seeds [229, 230, 231]
- Loss (root): 0.741981 -> 0.108156 | (deeper): 0.913625 -> 0.023489

| Seed | Root Chg | Exact ID | Success | Ranker Q | J217 Q | Entropy Q | Greedy Q | DP Q | Save G | Save J217 | Gap DP | Gap E | PASS | Comp |
|-----:|---------:|---------:|---------|---------:|-------:|----------:|---------:|-----:|-------:|----------:|-------:|------:|:----:|:----:|
| 232 | 57/64 | 512/512 | 100.00% (512) | 2.639 | 2.773 | 2.625 | 2.945 | 2.619 | +0.307 | +0.135 | +0.020 | +0.014 | PASS | PASS |
| 233 | 54/64 | 512/512 | 99.80% (511) | 2.662 | 2.785 | 2.658 | 2.930 | 2.650 | +0.268 | +0.123 | +0.012 | +0.004 | PASS | PASS |
| 234 | 54/64 | 512/512 | 100.00% (512) | 2.619 | 2.730 | 2.604 | 2.938 | 2.600 | +0.318 | +0.111 | +0.020 | +0.016 | PASS | PASS |

## Scope & Limitations

- Trained only on J204 `reply-check.json` seeds 229..231; evaluated frozen on J213 `fresh-stops.json` seeds 232..234.
- Known test worlds used for motivation; no claim of prospective generalization or timing.
- No DP or lookahead during inference. Pure child fixed to 0; impure child `softplus(linear)`.
- No weights saved. Do not claim equivalence.

## Replication and interpretation

The [first fit](rank-queries.json) and [repeat](rank-queries-repeat.json)
used the same seeds. Their numerical records differ, but every case had
the same question path and chosen plan. Both preserved all 1,536 plan
choices and achieved 1,535 simulator goals.

The ranker used 4,055 replies across these situations. The previous
scorer used 4,244, balanced splitting 4,512, entropy 4,038 and exact
search 4,029. The ranker changed the first question in 165 of 192
groups. The change combined pairwise training, greater emphasis on
first decisions and a softplus output for mixed groups. The comparison
cannot isolate the contribution of any one change.

Every world had to retain all plan choices, reach at least 98% of goals,
save at least 0.10 questions per situation over balanced splitting and
0.07 over J217, and stay within 0.05 of optimal. The separate tolerance
of 0.02 above entropy was met, although entropy used fewer questions
in every world. These figures measure the 321-parameter question scorer
on frozen planner outputs. The underlying world model was unchanged.
