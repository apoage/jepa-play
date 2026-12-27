# The value of choosing when to stop

J526–528 tested the task before fitting. With inspection costing 0.01, an adaptive policy beats the best fixed number of observations by **0.00875 per episode** at each of four prices. This is an analytical ceiling. No neural controller was scored.

## Protocol

The environment draws four independent fair bits. Enumerate all 16 orders with equal weight, including constants. At reset the agent sees only the price. It can inspect the next bit at a cost, buy a uniform draw (READ) or abstain. A purchase earns the full bag's positive fraction minus price in expectation. Inspection costs apply to either terminal decision. Inputs retain the price and show only the latest signed bit after inspection. The environment gives no clock or count. The agent can inspect at most four times.

Require all four prices to show a strict advantage over every fixed depth from zero through four, multiple optimal stopping depths across the live episodes, and reachable identical observations with disjoint optimal actions. Grant each fixed-depth policy the optimal conditional terminal choice. Exact ties favor abstention, then purchase, then another inspection.

| Price | Adaptive mean | Best fixed mean | Advantage |
|---|---:|---:|---:|
| 7/16 | 27/256 | 619/6400 | 7/800 |
| 9/16 | 11/256 | 219/6400 | 7/800 |
| 13/32 | 65/512 | 1513/12800 | 7/800 |
| 19/32 | 17/512 | 313/12800 | 7/800 |

**Passed.** At every price, four episodes stopped after two inspections, six after three and six after four. The mean is 3.125. The adaptive policy saves inspection costs. After scoring, we strengthened the observation check by matching depth too. At the two lower prices, 000 and 010 require different actions. At the two higher prices, 00 and 10 do too.

The dynamic program compares abstention, expected purchase value and the mean of both possible continuations less inspection cost. A separate enumeration combines attainable purchase, inspection and purchased positive-count totals from causal subtrees. Both match the live replay. Python supplies the full strategy in this test. Counting positives and elapsed inspections with a price threshold is a simple alternative to learning. The two additional prices test a changed input, with no evidence of a new strategy.

Run `python -m experiments.inspection_audit` from the repository root. No sampling or optimizer is involved.
