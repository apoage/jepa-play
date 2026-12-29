# Round 173 · Four training slots expose a missing decision

**The larger curriculum helped without adding weights. The full gate failed.** Replacing three training slots with four improved the frozen planner's shortest-plan count by 77 to 112 of 512 at 32 slots. One sixteen-slot run reached the goal without issuing STOP in time. Two 32-slot fits missed the 99% threshold.

| Slots | Three-slot training, shortest / 512 | Four-slot training, shortest / 512 | Gain |
|---|---|---|---|
| 3 | 512, 512, 512 | 512, 512, 512 | 0, 0, 0 |
| 5 | 512, 512, 512 | 512, 512, 512 | 0, 0, 0 |
| 8 | 511, 509, 512 | 512, 512, 512 | 1, 3, 0 |
| 16 | 494, 489, 499 | 512, 512, 509 | 18, 23, 10 |
| 32 | 417, 392, 420 | 507, 504, 497 | 90, 112, 77 |

These are matched evaluations on new worlds, with seeds 11, 12 and 13 in order. Hard routing gave zero wrong stops in either condition. Timeouts fell from 83 to one, including 54 and one respectively that finished in the right arrangement without STOP. The new head passed 12 of 15 cells, the old one eight. Both cleared the multi-step advantage over all three controls wherever required. We required all [round 172 criteria](exchange-plan.md) in every cell, no decrease in shortest count and at least ten extra shortest plans per fit at both 16 and 32 slots. The last two conditions passed.

In three slots, swapping two misplaced items always puts at least one in place. In four slots there are 24 combinations of permutation and misplaced pair that fix neither item, all among the nine arrangements with no item in place. Exhaustive enumeration confirmed this distinction. The extra examples could help explain the improvement. Training uses more pair comparisons and labels per example, and the goal distribution changes too. This test cannot isolate what the network learned.

Scripted state updates gave the same commands as the hard sender rule on all paired trials. Soft transport produced only 264, 475 and 479 shortest plans at size 32 with the new head. Independent review replayed all command tapes and reconstructed the goals. The tapes do not certify every intermediate latent state. The supplied pair features, legality mask and observation format remain identical to round 172. No teacher, external memory or simulator search runs during planning.

Repeat the [head fit](exchange-plan.md) with `--slots 4` into another directory. Use the same 512 training states by count and seed 880000, 98 weights, Adam schedule and frozen operators. Evaluate both head directories with `--fresh`, development seed 11 first, then 885500 + N in separate fresh output directories. The larger curriculum is an experimental challenger.
