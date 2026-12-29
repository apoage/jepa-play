# Round 141 · Does correction transfer across time?

**The frozen dual policy missed both timing gates.** When the new goal arrived one decision earlier, simply carrying the latest goal solved all 64 groups. One decision later, that same control solved none. The benefit of maintaining two recurrent states depends on when the change happens.

| Change tick | Dual strict groups by delay | Cold | Hold |
|---|---|---|---|
| 1 | 32 + 28 | 29 + 2 | 32 + 32 |
| 3 | 31 + 27 | 24 + 9 | 0 + 0 |

Each column gives brief correction groups out of 32 for delay one and 32 for delay three. The dual policy timed out twice on the longer delay at each change time. Require the [original correction gates](checkpoint-panel.md) separately at each tick plus at least 16 more strict groups than each control. Both the minimum of 29 per delay and the timeout rule failed.

Run [run_j691_panel](../../experiments/checkpoint_panel.py) on the same fit 2902 as [round 140](dual-memory.md), with change_tick set to 1 or 3. Development seed 11 preceded seeds 724000–724031. The original tick was 2. Only the simulator and prefix checks know the tick. The model sees observations. Both timings precede the earliest fork. The failure does not establish what happens after taking a wrong branch.
