# Round 174 · Can observed actions replace a hand-written training rule?

The planner can learn from the first move of a random walk given its destination. **It remains unreliable.** One fit stopped in the wrong order even on a three-slot problem. Only seven of twelve required conditions passed. Keep the [four-slot supervised planner](four-slots.md) as the comparison.

| Slots | Supervised shortest / 512 | Recorded shortest / 512 | Wrong stops, recorded | Timeouts, recorded |
|---|---|---|---|---|
| 3 | 512, 512, 512 | 512, 512, 511 | 0, 0, 1 | 0, 0, 0 |
| 5 | 512, 512, 512 | 512, 512, 512 | 0, 0, 0 | 0, 0, 0 |
| 8 | 512, 512, 512 | 512, 509, 510 | 0, 0, 1 | 0, 0, 1 |
| 16 | 512, 510, 510 | 508, 490, 500 | 0, 0, 9 | 0, 4, 0 |
| 32 | 507, 506, 495 | 484, 396, 464 | 0, 0, 25 | 3, 28, 1 |

A zero-length walk teaches STOP. Longer walks use uniformly sampled pairs with replacement. Keep the recorded first move even if later moves undo it. Of 512 walks, 75 were longer than necessary. An audit found 439 acceptable first commands, versus 136 after shuffling the targets. The training code uses neither an optimality filter nor the earlier fixed-point mask. The environment still demonstrates actions, and the model receives the complete endpoint.

Through size 16 every fit had to pass the [original action criteria](exchange-plan.md), finish within five shortest solutions of the supervised count, and beat shuffled training by 25 percentage points on multi-step goals. Shuffled heads got no shortest multi-step plans. The comparison to supervision failed on two sixteen-slot fits. At five slots seed 13 hit every target but the initialized head already solved 175 of 230 multi-step worlds. The 55 additional successes missed the required 25-point margin in both trained conditions. Size 32 was an additional stress test. Complete tape replay verified the counts independently.

With the [same frozen predictors](role-operator.md), run `python -m experiments.exchange_walk FITS/jepa-11.npz OUT --seed 11` under a GPU lease, repeating for 12 and 13. Evaluate the walk, shuffled and round 173 head directories separately using `experiments.exchange_eval` with `--walk`, first with `--dev`, then on new seed 888500 + N. FP32 highest, Adam 0.003, batch 64, 1,500 steps, 98 head values. All fits share 512 four-slot starts from 880000, 128 walks per length 0 through 3 from 888000. Shuffle seed 888001. The reference has the same start vectors, fit budget and architecture, with a different endpoint distribution and supervision rule.
