# Round 169 · More capacity did not fix report selection

The [history controller](history-control.md) had been handed two relevant signs. This time it saw four reports, two about the queried subject and two about another. The larger model usually solved the familiar ordering. **It completed zero of 64 groups on the new orderings in every fit and delay.** Neither width qualifies.

| Active / stored values | Seed | Familiar ABAB | Held ABBA and BAAB | Prior 20 conditions |
|---|---:|---|---|---|
| 12,808 / 18,540 | 11 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |
| | 12 | 10, 10, 10 | 0, 0, 0 | 10, 10, 10 |
| | 13 | 27, 27, 27 | 7, 7, 7 | 30, 30, 30 |
| 63,634 / 72,634 | 11 | 63, 63, 63 | 0, 0, 0 | 64, 64, 64 |
| | 12 | 64, 64, 64 | 0, 0, 0 | 64, 64, 64 |
| | 13 | 64, 64, 63 | 0, 0, 0 | 64, 64, 64 |

Cells give strict groups at gaps 1, 2 and 4. Every held winner also passed the prior conditions. Every challenger still made premature decisions and used the wrong number of secondary reads in some episodes. All models completed zero groups under the separate unmarked corruption stress. The previous checkpoint retained 64, 63 and 64 groups across the three seeds at each delay, with zero held groups. This narrows the earlier perfect score to its original worlds.

## What was supplied

The model receives a query multiplied elementwise by each report key, plus a signed reading. A is the queried key. B is a separate random key. A rule selecting the two largest inner products and comparing their signs identified every supplied reliability flag. The task ties disagreement to a provisional first source. It supplies four prefix observations even if the controller makes an incorrect prefix decision, which invalidates the episode. The policy controls which live store to inspect, whether to verify and when to answer or abstain.

We required at least 58/64 joint worlds on every fit and delay, zero prefix, premature, refusal, verification legality and read-count errors, and a 20-group lead over the prior checkpoint, swapped keys, erased keys and recurrent reset. Every control had zero complete held groups. Swapping keys is a deliberate mismatch with the original task labels. A zero strict score alone does not establish that the policy used them correctly.

## Reproduce

Run `experiments.keyed_fit FITS` under a GPU lease as a Python module. Place the old policy files under `FITS/reference`. Replay with `experiments.keyed_eval FITS OUT --seed 11 --dev`, then fresh output paths without the development flag for seeds 11, 12 and 13. Training used local FP32 highest, Adam 0.001, 2,000 updates of 64 examples on 864000–864127, delays 1 and 2, layouts ABAB and BABA and prior examples. The distractor pair varied deterministically with the training seed. Held worlds 864500–864563 crossed all four distractor pairs, both target signs, two new layouts and four modes. The first-source contradiction was withheld from prefix training. Each group required all 12 backbone variants. Seed 11 ran on a CMP 170HX and the other seeds on separate RTX 3090s for frozen evaluation. An independent audit reproduced the intersections and checked the 2,205 saved transcript arrays for consistency. The comparison holds updates fixed. Wider models cost more computation.
