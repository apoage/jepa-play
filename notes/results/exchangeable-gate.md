# A predictable observation can still make a poor control test

**Reject this configuration before fitting.** In [the four-bit task](inspection-value.md), predicting the next independent fair bit could not teach a history-dependent belief. We changed the prior to make prediction informative and increased the horizon. Two independent exact calculations agreed, but the new environment missed all three kinds of acceptance criteria.

## Predeclared task

Draw a total S uniformly from zero through eight, then uniformly permute S positive bits and 8−S negatives. After seeing k positives in t inspections, the next bit is positive with probability (k+1)/(t+2). Inspecting costs 1/50. At any time buy for S/8 minus price, or abstain for zero. Deduct all inspection costs. Resolve ties in the order abstain, buy, inspect.

Compare conditional count recursion with bottom-up enumeration of all 256 strings weighted by their exact prior. Require agreement at all 511 prefixes per price and all nine fixed depths. Both methods agree. For each price require at least 0.005 more expected utility than the strongest fixed depth, multiple stopping depths and reachable prefixes with identical depth and latest bit but disjoint optimal actions. Require every held price to differ from every training price at some shared reachable prefix with disjoint optimal actions. Reachability follows the specified tie priority.

| Prices | Intended split | Advantage | Stopping depths |
|---|---|---:|---|
| 5/16, 11/16 | train | 1/100 | 1, 2 |
| 7/16, 9/16 | train | 13/4800 | 1, 2, 3, 4 |
| 3/8, 5/8 | held | 1/100 | 1, 2 |
| 15/32, 17/32 | held | 0 | 1 |

None of the eight prices produced the required matched-depth history witness on the canonical routes. The two central held prices always stopped after one observation. The pair 3/8 and 5/16 had no disjoint optimal choices on shared reachable prefixes. The same held for 5/8 and 11/16.

This is an analytical task-design failure. It provides no evidence about the effect of a predictive loss on a neural controller. No model was trained and no random sampling was used. Reproduce with `python -m experiments.exchangeable_audit` and inspect the printed decision.
