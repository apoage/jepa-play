# Round 95 · What does the history buy?

**The selected pair missed the gate.** Both 2901 fits take different actions after different histories at the same price, depth and latest bit. Their average payoff beat the strongest clock-and-last-bit rule in seven of eight comparisons. On RTX at 13/32, the rule earned 0.000625 more.

## Scope and predeclared comparison

This is a post hoc analysis of [round 94](active-probe.md). We chose 2901 on both devices because it alone passed the fixed-depth test on both. Before calculating the clock bound we required each of these two fits at every price to beat the bound strictly, take only legal actions and exhibit two reachable legal histories ending at the same depth and latest bit with different next actions. No new fits or worlds.

The control has access to a perfect clock, current price and latest bit. At reset it sees no bit. Enumerate all 8,748 deterministic legal tables independently per price. Seven states offer three choices and the two final states offer two. Optimize mean payoff across all 16 equally likely bags, with no table choice based on the hidden bag. We checked the integer calculation against a second enumeration using exact fractions. The first comparison stopped because the second implementation accepted a floating price into its fraction arithmetic. Converting the price to a fraction before enumeration restored exact agreement.

| Price | Best clock rule | RTX 2901 minus rule | CMP 2901 minus rule |
|---|---:|---:|---:|
| 7/16 | 131/1280 | +0.000625 | +0.000625 |
| 9/16 | 51/1280 | +0.00046875 | +0.00046875 |
| 13/32 | 317/2560 | −0.000625 | +0.000625 |
| 19/32 | 77/2560 | +0.003125 | +0.003125 |

At both lower prices, prefixes 000 and 010 witness different choices. At both higher prices the pair is 00 and 10. Neither 2901 fit made illegal moves. The comparison shows history sensitivity. It does not establish a general representation of evidence.

Across the other fits, 2902 cleared the three conditions at zero prices on either device. RTX 2903 cleared them only at 9/16 and CMP 2903 only at 7/16. The overall count is 9 of 24 fit-price combinations. These comparisons share worlds and training labels.

Run `python -m experiments.clock_audit RTX_ACTIONS_JSON CMP_ACTIONS_JSON` on the two J529 archives. The last line reports the selected-pair decision.
