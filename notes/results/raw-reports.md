# Round 179 · Can the controller learn which reports refer to the query?

The [two-value selector](selective-reports.md) worked with an explicit dot product. When given separate query and report keys, a learned bilinear function passed up to 59 of 64 groups. **Neither learned comparator met the reliability requirement.** Retain the selector with its explicit similarity computation.

| Comparator | Joint groups | Direct labels | Shuffled targets | Frozen random | Correct writes or skips / 196,608 |
|---|---|---|---|---|---|
| Bilinear | 59, 59, 56 | 56, 55, 56 | 14, 15, 17 | 12, 15, 14 | 188928, 188928, 184320 |
| Tanh MLP | 30, 29, 33 | 56, 60, 57 | 10, 13, 13 | 13, 15, 10 | 142848, 136704, 148992 |

Counts are per delay, in seed order 11–13. Delays 1, 2 and 4 repeated these results. Direct, shuffled and random columns show strict held groups. All prior conditions passed on the unchanged branch. The scalar and scripted comparisons passed all 64 groups. Erasing report keys, clearing state or always writing gave zero. Swapping keys gave zero for bilinear and 1, 4 and 0 for MLP. Silent corruption continued to defeat every group.

The bilinear comparator had 1,040, 944 and 1,794 premature responses per delay across repeated variants. Secondary read counts were wrong 1,540, 1,528 and 2,652 times. These errors can overlap. MLP produced at least 6,712 premature responses per delay. Neither comparator made an illegal verification, false refusal or prefix action error. The same queries repeat across variants, so the tick counts are not independent samples.

## What the learner received

Each report supplies two separate 31-dimensional unit vectors and a sign. Only the two vectors enter a shared scorer. The bilinear arm uses a zero-initialized matrix and bias with 962 parameters. It provides multiplicative interactions by design. The other concatenates the keys and uses 32 tanh units with 2,049 parameters. Combined active counts are 13,770 and 14,857. The body still receives the prior handcrafted key products. The clean endpoint teacher knows the relevant reports and the write mechanism still controls both state and previous action. The scripted approach matches the architecture's aim much more cheaply.

Use the [round 177](selective-reports.md) policy and gate files together in FITS. Under a GPU lease run `python -m experiments.report_raw_fit FITS/policy-11.npz FITS --seed 11`, repeating for 12 and 13. Evaluate with `python -m experiments.report_raw_eval FITS OUT --seed 11` per fit, using `--dev` first in a separate directory. Adam 0.003, batch 64, 1,500 steps, FP32 highest, same data and batches as round 177. The frozen random bilinear control uses Glorot weights instead of the zero training start. The MLP random control uses its initial weights. World 11 preceded new worlds 911500–911563. One seed per GPU as before.

Every fit and delay needed 58 joint groups, no listed errors, more than 99% correct writes, a 20-group lead over random, shuffled, reset and swapped keys and no more than two groups lost against the scalar selector. All 18 cells failed.

Independent review reconstructed all 18 decision records without a mismatch. The scalar and raw arms differ in feature access, and the two raw architectures differ in both size and initialization.
