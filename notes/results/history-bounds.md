# Does deciding to read require history?

J517–518 is an analytical check of a proposed environment. No model was fitted or scored. Four mandatory frames each reveal one binary item from a complete bag. The last supplies a price. READ buys a uniform draw worth its binary value less the price. ABSTAIN earns zero. The harness forces the prefix and supplies a new observation encoding in slots 66 and 67. Only the last choice is under test.

Before scoring we required zero mean regret for exact count plus price and positive regret for every restricted rule on all 14 nonconstant orders at both held prices. For each distinct input to a rule, choose whichever fixed action has higher mean payoff in that group. Compare with choosing optimally on every case. The lead also summed the smaller of the positive and negative payoff magnitudes in each group using exact fractions.

| Cases | Count and price | Price alone (final frame) | Last item and price | Entire history without price |
|---|---:|---:|---:|---:|
| 12 training | 0 | 1/24 | 1/48 | 1/48 |
| 16 unseen orders | 0 | 1/32 | 1/32 | 1/32 |
| 28 held prices | 0 | 1/56 | 1/56 | 9/224 |

**Passed.** At price 5/16, histories 0001 and 0011 share a final item and final frame but require opposite decisions. A simple count suffices. Training uses equal endpoints and prices 3/8 and 5/8. Unseen orders have opposite endpoints. Held prices 5/16 and 11/16 cover both order sets. These prices preserve the same label thresholds, so a low/high price bit suffices in combination with the count. Even perfect behavior would leave numerical price extrapolation and autonomous acquisition of the four observations untested.

Reproduce from the repository root with the existing environment. No sampling is involved.

```python
from experiments.evidence_history import cases
from experiments.history_bounds import bounds
for split in ("train", "unseen_order", "unseen_price"):
    print(split, bounds(cases(split)))
```
