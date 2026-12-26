# J217-query-scorer

Can a tiny JAX MLP (8 -> 32 tanh -> 1 linear, 321 parameters) distilled from J216 optimal DP costs replace query-tree search across unseen worlds?

- Overall PASS (all eval seeds): **FAIL**
- Stronger gate (also >=0.03 below entropy each seed): **FAIL**
- Frozen fingerprint matched before/after eval: **True**
- Train examples: **32167** (1909 pure), seeds [229, 230, 231], MSE 0.158009 -> 0.000496

| Seed | Resolved | Exact ID | Success | Scorer Q | Entropy Q | Greedy Q | DP Q | Save vs G | Gap vs DP | Save vs E | MaxD (S/E/G/O) | PASS | Stronger |
|-----:|---------:|---------:|---------|---------:|----------:|---------:|-----:|----------:|----------:|----------:|---------------:|:----:|:--------:|
| 232 | 512/512 | 512/512 | 100.00% (512) | 2.773 | 2.625 | 2.945 | 2.619 | +0.172 | +0.154 | -0.148 | 4/3/3/3 | FAIL | FAIL |
| 233 | 512/512 | 512/512 | 99.80% (511) | 2.785 | 2.658 | 2.930 | 2.650 | +0.145 | +0.135 | -0.127 | 4/4/3/4 | FAIL | FAIL |
| 234 | 512/512 | 512/512 | 100.00% (512) | 2.730 | 2.604 | 2.938 | 2.600 | +0.207 | +0.131 | -0.127 | 4/4/3/4 | FAIL | FAIL |

## Scope & Limitations

- Trained only on J204 `reply-check.json` seeds 229..231; evaluated frozen on J213 `fresh-stops.json` seeds 232..234.
- No DP or lookahead during inference. Pure child fixed to cost 0; predicted child costs clamped >= 0.
- No weights saved. No timing claims.

## Replication and interpretation

The [first fit](query-scorer.json) and [repeat](query-scorer-repeat.json)
used the same seeds. Final training MSE differed slightly (0.000496 and
0.000497 rounded). Both gave identical case records, including question
paths and plan choices. The evaluation worlds were held out of scorer
training but had already been studied in J213 and J216.

The learned scorer used 4,244 replies on 1,536 situations. Balanced
splitting used 4,512, conditional entropy 4,038 and exact search 4,029.
Each world required all original plan choices preserved, at least 98%
goal success, at least 0.10 fewer questions per situation than balanced
splitting and a gap of at most 0.10 to exact search. Both fits missed
that last requirement on all three worlds. Entropy was already within
0.01 of optimal on each world, leaving too little room to beat it by
the separate 0.03 target while preserving every plan.
