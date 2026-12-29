# Round 189 · Learning which measurements to trust

A predictor learned to reduce its reliance on two noisy channels. Both initializations passed all 36 nominal reliability checks. **Neither passed any of the 36 degraded checks.** All twelve comparisons cleared the separate improvement threshold against unmasked nearest matching and shuffled training. We are parking this family of sensor variants. The retained question is how a controller should respond when its current estimate is unreliable.

## Redirected actuator, two noisy channels

| Source decision | Correct STOP | Wrong STOP | Timeout | Exact source path | Collision |
|---|---:|---:|---:|---:|---:|
| Unmasked nearest | 541 | 580 | 1,951 | 360 | 2,690 |
| Identity, untrained | 546 | 645 | 1,881 | 411 | 2,617 |
| Identity then trained | 2,911 | 44 | 117 | 2,874 | 193 |
| Random, untrained | 205 | 706 | 2,161 | 137 | 2,909 |
| Random then trained | 3,023 | 8 | 41 | 3,018 | 53 |
| Identity then shuffled training | 4 | 2,964 | 104 | 3 | 150 |
| Nearest with known channel mask | 3,072 | 0 | 0 | 3,072 | 0 |

All totals count runs across three fits, two domains and two sizes. Fits reuse worlds. The masked control receives the identity of the two unreliable channels and discards both. It is an oracle reference with privileged information. Its advantage need not come entirely from knowing the damaged channels. The larger total from a random start is descriptive. Both starts were fixed before scoring.

## Mechanism and limits

Keep the [same planner](initialized-repair.md). For each reading, a learned 8 × 8 matrix transforms its difference from each prior slot projection. A learned positive inverse temperature scales negative squared distances. Softmax makes slots compete to explain the reading. Code compares this distribution with the supplied address indicator, takes the maximum absolute difference across readings and thresholds it at 0.5 during inference. Neither that comparison nor the threshold was learned. The rule cannot guarantee that the predicted update preserves a permutation.

The same 4,500 values include 65 updated from predicted next states. No label identifies the unreliable channels. On the identity-start fits, row norms for the two damaged channels ended between 0.39 and 0.55, compared with 1.46 to 1.67 for the rest. Many matrices and temperatures produce the same scaled squared distances. These weights describe one fit and do not identify a unique transformation. The distortion was stationary across fitting and evaluation. This tests calibration and transfer across object counts, names and the redirected side. It says little about adaptation to newly damaged channels during a run.

With nominal readings both trained variants solved all 9,216 runs with exact sources and preserved all clean commands. With degraded readings, identity-start training produced 46 wrong stops on ordinary actions and 48 on dropped ones. Random-start training produced six and fourteen respectively. A successful final STOP can conceal a corrupt update. We need reliable feedback or a way for the model to request another observation before trusting that state.

## Reproduce

Follow the [round 188 layout](initialized-repair.md#gates-and-reproduction) for the frozen planner and label bank. No trainable sensor checkpoint is required. Run the same stage loop with `experiments.competitive_repair` and stages `before fit after` in a fresh directory, under a GPU lease. Primary seeds change to 964500, 964600, 964700 and 964800 plus N. Draws are paired. Noise standard deviation is 0.02 in all channels for nominal evaluation. Multiply the first two channels' noise by 40 for training and degraded evaluation. Train for 2,000 steps on the same 512 examples, seeds and optimizer settings as round 188. Initialize the matrix to identity or independent normal entries divided by the square root of eight. Initial inverse temperature is four. The underlying action and goal rules are unchanged.

Each seed, domain, size, noise level and fault condition requires at least 99% correct STOP, exact first participants and exact source paths separately. Allow zero wrong stops and collisions. Nominal clean commands must match binary. Per seed and domain, degraded redirects must exceed both unmasked nearest and shuffled training by at least ten percentage points pooled over sizes. This requires at least 52 additional successes out of 512. Independent physical replay checked all commands, goals, inferred pointers, collisions and raw counts.
