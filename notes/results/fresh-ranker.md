# J220-fresh-ranker
**Round status — partial.** Independent review verified both numerical outcomes. The archived J217 logs missed the full-precision requirement. See the logging deviation below.

Prospective transfer of J219 pairwise ranking scorer vs J217 MSE scorer on three freshly trained J204 planner worlds (seeds 235, 236, 237 mapped to specs 229, 230, 231). Both scorers are fitted once each unchanged on J204 `reply-check.json` (seeds 229..231 ONLY) and frozen before any fresh world is generated.

- Structural gates & distinct fits: **PASS**
- Frozen fingerprints verified (before fresh worlds == after eval): **True**
- Overall PASS (all eval seeds): **PASS**
- Competitive test (also <=0.02 above entropy each seed): **FAIL**
- J219 train pairs: **2555546** (19906 root, 2535640 deeper) | root loss 0.741981 -> 0.108154 | deeper loss 0.913627 -> 0.023487
- J217 train examples: **32167** (1909 pure) | MSE 0.158009 -> 0.000497

| Seed | Src | Root Chg | Exact ID | Success | Ranker Q | J217 Q | Entropy Q | Greedy Q | DP Q | Save G | Save J217 | Gap DP | Gap E | PASS | Comp |
|-----:|----:|---------:|---------:|---------|---------:|-------:|----------:|---------:|-----:|-------:|----------:|-------:|------:|:----:|:----:|
| 235 | 229 | 57/64 | 512/512 | 99.80% (511) | 2.654 | 2.750 | 2.633 | 2.934 | 2.621 | +0.279 | +0.096 | +0.033 | +0.021 | PASS | FAIL |
| 236 | 230 | 60/64 | 512/512 | 99.80% (511) | 2.668 | 2.805 | 2.662 | 2.941 | 2.660 | +0.273 | +0.137 | +0.008 | +0.006 | PASS | PASS |
| 237 | 231 | 61/64 | 512/512 | 100.00% (512) | 2.672 | 2.816 | 2.664 | 2.918 | 2.660 | +0.246 | +0.145 | +0.012 | +0.008 | PASS | PASS |

## Scope & Limitations

- Trained only on J204 `reply-check.json` seeds 229..231; no J213 data or archived scorer results used.
- Fresh J204 worlds generated after both scorers were frozen (seeds 235, 236, 237).
- Live controls computed per seed: entropy, greedy, and exact DP.
- Raw differences reported; no equivalence claim. No weights or local paths saved.

## Independent repeat and interpretation

Both runs passed the main test and failed the stricter entropy comparison.
Each used 4,093 questions for the ranker, 4,075 for entropy, 4,502 for greedy
and 4,066 for optimal search. The earlier learned scorer used 4,286 questions
in the first run and 4,287 in [the repeat](fresh-ranker-repeat.json).
Only its seed 237 total changed, from 1,442 to 1,443. The fits differed.
On seed 235 the ranker spent 11 questions more than entropy. The limit
of 0.02 per case allowed at most 10 extra questions on 512 cases.

In each run the ranker preserved all 1,536 planner choices and reached
1,534 goals. These are same-seed repeats. The gain concerns question cost
with trusted answers and eight supplied possibilities per group. It provides
no evidence of improved underlying planner accuracy.

**Logging deviation.** J217 selected at full precision but its existing
logger rounded candidate scores to eight decimal places in both archived
reports. All saved minima still select the recorded questions and all paths
replay. The original unrounded J217 scores cannot be verified from these
files. J219 scores are unrounded. The export helper now recomputes J217
scores from the same frozen scorer for future runs. Neither report was
regenerated after the logging fix.
