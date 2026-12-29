# Round 170 · A learned exchange survives recombination but loses latent fidelity

**The combined gate failed.** After one-step training with three actors, a 4,337-parameter predictive operator tracked every object's location and supported every one-step choice in tests with up to eight actors and 16 exchanges. Its continuous state drifted beyond the allowed error in 16 of 45 cells. Every 16-step cell failed that requirement.

## What learned

An online encoder maps 32-dimensional random objects to normalized codes. A shared 81-parameter tanh network scores which actor sends information to each receiver. Its three inputs are the two participation flags and whether the slots are identical. A softmax over senders mixes the current states. The operator repeats without resetting, renormalizing or seeing new objects. The JEPA arm predicts stopped EMA codes of the post-exchange objects with latent squared error and 0.1 times SIGReg on online encodings. Each fit stores 8,593 values including the target encoder.

Python assigns actors to slots, specifies who is trading and supplies the sequence. For each requested object it offers STOP or an exchange involving slot zero. STOP preserves the state directly. The harness rolls out every candidate and picks the largest cosine to the requested object's initial code. This is a test of prediction and retrieval. The model did not schedule these actions or learn when to stop.

| Objective or initialization | All assignments correct | All one-step choices correct | Both |
|---|---:|---:|---:|
| JEPA | 5,760 | 5,760 | 5,760 |
| Supervised assignment | 2,637 | 5,493 | 2,636 |
| Shuffled commands | 414 | 386 | 313 |
| Random | 0 | 121 | 0 |
| Authored | 5,760 | 5,760 | 5,760 |
| Authored then JEPA | 5,760 | 5,760 | 5,760 |

These totals reuse 128 worlds per size over three fits and five depths. The supervised arm used assignment cross-entropy, online dot products and no SIGReg. It matched JEPA on one-step assignments and retained 5,992 of 6,144 individual action choices at depth 16, despite no fully correct assignment groups at that depth. It tied JEPA on action selection with three actors. There is no blanket superiority claim. A directly authored scorer solved the task with a random encoder. Its programmed cases preserve a nonparticipant's own state and select the other participant for a trade.

## How far did the recurrent state move?

Median relative L2 distance over 128 worlds compares all predicted slots to the true permutation of their initial codes. **Bold** entries miss the strict 0.1 ceiling.

| Fit | Actors | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|---:|
| 11 | 3 | 0.0107 | 0.0210 | 0.0415 | 0.0803 | **0.1521** |
| 11 | 5 | 0.0175 | 0.0346 | 0.0676 | **0.1303** | **0.2412** |
| 11 | 8 | 0.0288 | 0.0567 | **0.1100** | **0.2073** | **0.3685** |
| 12 | 3 | 0.0125 | 0.0218 | 0.0444 | 0.0860 | **0.1627** |
| 12 | 5 | 0.0175 | 0.0340 | 0.0653 | **0.1259** | **0.2350** |
| 12 | 8 | 0.0251 | 0.0492 | 0.0953 | **0.1797** | **0.3254** |
| 13 | 3 | 0.0094 | 0.0177 | 0.0353 | 0.0684 | **0.1317** |
| 13 | 5 | 0.0142 | 0.0277 | 0.0543 | **0.1056** | **0.1983** |
| 13 | 8 | 0.0219 | 0.0431 | 0.0841 | **0.1606** | **0.2942** |

Each fit, size and depth also required at least 122/128 joint worlds, finite states and mean channel standard deviation above 0.1. At depth 16 each needed a 25-world lead over both random and shuffled controls. All these checks passed. Independent review reconstructed the permutations, action targets, counts and summaries. The archived reductions lack intermediate latent vectors, so this check did not independently reproduce the cosine or distance computation.

## Reproduce

Run `experiments.role_fit FITS --seed 11` under a GPU lease, then repeat for seeds 12 and 13 in that directory. Run `experiments.role_eval FITS DEV --dev` and `experiments.role_eval FITS PRIMARY` as Python modules. FP32 highest, Adam 0.003, batch 64, 1,500 updates. Each fitted arm saw 512 shared three-actor worlds from seed 868000, each with a single exchange or no-op. Development used 11. Held seed 868500 supplied new unit Gaussian objects with 3, 5 and 8 actors. No teacher or external store was used.
