# Round 137 · Visible goals bypass the memory gate

**Preserving visible input restored the primary fit’s earlier actions but broke correction.** This is an authored intervention with the same weights. On visible ticks it sets exposure to one. Otherwise the learned gate still controls the register.

| Fit | Early / 1792 | Late / 1792 | Safe missing / 1792 | Pulse / 64 | Sustained / 64 |
|---|---:|---:|---:|---:|---:|
| Original register 2902 | 1788 | 1786 | 1792 | 64 | 64 |
| Protected 2902 | 1792 | 1792 | 1792 | 21 | 0 |
| Protected 2901 | 1792 | 1792 | 1792 | 52 | 27 |
| Protected 2903 | 1701 | 1791 | 1792 | 25 | 0 |

Use [the frozen panel](checkpoint-panel.md) with seeds 709000–709031 and model protected. Require all previous gates and no lost late successes against compact. Primary 2902 was fixed before scoring. The other fits test absolute thresholds only. No fit passed. All erased groups failed. The primary protected model matched compact 2902 action for action across all 5,376 ordinary episodes. Its parameter digest matched the original register. Replication 2903 had five unsupported early answers. All runs rendered all 58 sampled tiles.

The authored bypass makes the learned exposure ineffective during a continuously visible correction. This rules out simply protecting every visible tick as a sufficient integration strategy here. Test whether a recurrent update triggered by a changed observation can preserve earlier behavior without receiving the evaluator’s schedule.
