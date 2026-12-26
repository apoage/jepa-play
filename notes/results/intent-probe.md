# J302 · A readable intention can still lead to a wrong turn

**The final-state probe failed its 80% gate.** Immediately before the fork, a linear decoder recovered the intended side for both members of all 62 qualifying pairs. Immediately before the answer, a separately fitted decoder succeeded on 37 of 62 pairs (59.7%). The frozen controller answered in both worlds on all 62 pairs.

| Controller seed | Eligible pairs out of 512 | Both correct before fork | Both correct before answer |
| --- | ---: | ---: | ---: |
| 2501 | 0 | No evidence | No evidence |
| 2502 | 11 | 11 | 3 |
| 2503 | 51 | 51 | 34 |

The fork result rules out complete loss of the intended side before the decision in these cases. It does not show that the controller uses the same feature as the decoder. The later drop could reflect a change in representation, a limitation of the linear decoder, or a loss of information. The two decoders operate on different states. Neither changes an action.

## How pairs enter the test

We used [J301's matched mistakes](natural-errors.md) with fresh vectors. The two worlds imply opposite correct choices from their previews. They share the goal and have identical packed observations after the previews along the matched route. A swapped memory continuation lets a wrong choice reach the real goal leaf. Each member runs independently with all seven actions available. A pair qualifies only if the two policies naturally take the same specified route through the fork, local miss, read and inspection to that leaf. The route is correct for the clean member and wrong for its partner.

Of 1,536 pairs, the conflict member alone departed from the required prefix in 1,316, the clean member alone in 23, and both in 135. Departures include successful avoidance of the mistake. The 62 matches span 45 distinct vector seeds and are heavily concentrated in fit 2503. The rates describe this selected failure mode. They cannot establish accuracy on all decisions or the prevalence of an error.

The predeclared minimum was 16 eligible pairs across eight distinct seeds. Success required both independent side predictions correct on at least 80% of eligible pairs before the answer. The current observation alone and executed fork action alone each had to separate zero pairs. Both controls have identical inputs across each pair and opposite targets, so zero is an analytical bound verified from input equality.

## What was fitted

The [J295 controller](memory-control.md) stayed frozen at 15,727 parameters. Each probe receives only the 32 FP32 state entries entering step 6 or step 10. Labels are −1 when preview zero matches the goal and +1 otherwise. Each score is thresholded independently. Positive predicts +1, zero or negative predicts −1.

For each controller and time, we calibrated a separate linear ridge model with an intercept on 512 states. Inputs and targets were centered without rescaling, with penalty 0.001 on the summed squared-error objective. Calibration forced the same ten-action prefix in both worlds, with recurrent updates from the frozen model. Test actions were unforced. Calibration used seeds 302000–302063 and testing 303000–303127, crossed with both orders and goals at delay three. The controller never received probe scores, labels or pair identities.

RO02 independently checked every stored pair key and action prefix and recounted predictions from scores and preview labels for the eligible pairs. It confirmed the support and both counts. This check does not regenerate the neural states. CUDA reported a timing warning during execution. No timing claims rely on this run.

## Decision and reproduction

Test whether the existing fork representation can improve actual closed-loop choices under a fixed parameter budget. Preserve earlier tasks and stopping, and include a control for the cost of changing which action wins. A successful diagnostic decoder alone earns no policy credit.

Use the original CUDA backend to verify the J295 initialization fingerprints, and choose a fresh output directory.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- nice -n 19 taskset -c 6 .venv/bin/python -m experiments.intent_probe --data-dir .data/j295/first --output .data/j302/first
```
