# A delay-specific probe recovers part of the destination signal

J541 · **Failed the recovery gate on all six fits.** Training the probe at delay three rescued 111–162 strict pairs per fit compared with applying a delay-one probe there. Even so, the matched long-delay probe never reached 192/256 or mean cosine .15. The short-delay assay passed on every fit. Readout mismatch accounts for part of the earlier failure. The remaining drop concerns linear accessibility under this protocol. It cannot establish erasure.

[Code](../../experiments/delay_decode.py) · [Earlier assay and forced-branch controls](late-goal.md)

Use the same frozen J500 policies, with goals hidden. Python forces both branches and supplies swapped examples. Predict the difference of observed destination vectors. No live choice or controller update. Use identical identities across delays, train seeds 541000–541511, test 542000–542255, centered FP32 ridge with .001 on the unnormalized Gram matrix, highest JAX matmul precision. Require both swaps positive on at least 192 pairs, at least 26 more than shifted and cosine at least .15. Also require at least 26 more strict pairs for 33 than 13 in every fit. The first digit is training delay, the second is test delay.

| Device and seed | 11 | 13 | 31 | 33 | 33 shifted | 33 cosine |
|---|---:|---:|---:|---:|---:|---:|
| RTX 2901 | 201 | 17 | 31 | 167 | 54 | .1474 |
| RTX 2902 | 203 | 43 | 60 | 164 | 37 | .1487 |
| RTX 2903 | 210 | 14 | 34 | 173 | 43 | .1454 |
| CMP 2901 | 192 | 20 | 38 | 164 | 57 | .1479 |
| CMP 2902 | 202 | 48 | 51 | 159 | 40 | .1486 |
| CMP 2903 | 213 | 17 | 33 | 179 | 52 | .1499 |

Run `python -m experiments.delay_decode --fit FIT --out OUT` on each corresponding leased GPU. The independent float64 solve changed one strict count (CMP 2901, 13, from 20 to 21) without changing the decision. Device runs share seeds. Next prioritize useful action after delayed evidence over further probe tuning.
