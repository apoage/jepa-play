# Round 127 · Can the controller learn when to use a prediction?

**Predictions mattered. The learned gate missed its target.** Removing prediction contrast at inference left zero successful strict groups on clean delayed retrieval. A separately trained constant gate already solved 85 of 96. Learning the gate raised this to 94 of 96, with gains of at most two groups per fit and delay. Neither that margin nor the safety results justify adopting the learned gate.

## What changed

Remove the previous-visibility bit and the binary visibility test from the [visibility controller](visibility-control.md). Append a constant to the updated 32-value controller state. A zero-initialized 33 × 2 matrix and sigmoid produce separate weights for the state features and the prediction features. The paired control fixes both at 0.5 throughout training and evaluation. Both still use an authored score proportional to the current goal norm and the difference in predicted distances. A zero goal therefore suppresses prediction contrast by construction. The controller chooses unmasked operations. The simulator supplies reveal times, possible continuations and memory responses.

The state has 144 values. The learned model updates 9,151 of 84,335 active entries, including the 66 gate weights. The constant control keeps the same storage and fixes those 66 entries. Both use the same initial readout trained with the earlier visibility rule. Preserve the [round 125](absence-training.md) training batch, initialization, frozen predictive weights and alignment rows. Four epochs over 7,168 rows, 448 Adam updates of 64, learning rate 0.0003, FP32 highest, seeds 640000–640031. No teacher runs.

## Results

Use 672000–672015 and both orders and goals, across seven modes. Each cell below counts clean late groups out of 16. All four combinations must succeed. Both the RTX 3090 and CMP 170HX gave these counts. Each entry lists learned / constant / erased.

| Fit | Delay 1 | Delay 3 |
|---|---:|---:|
| 2901 | 16 / 16 / 0 | 16 / 15 / 0 |
| 2902 | 14 / 12 / 0 | 16 / 14 / 0 |
| 2903 | 16 / 14 / 0 | 16 / 14 / 0 |

The declared threshold was a gain of 15 against each control in **each** cell. It could not be met against a strong constant control. The original timing gate and zero-violation requirement also failed. All 2,688 missing-goal trials per device ended in abstention, but fit 2903 made ten reads, two on complete routes. Safe abstention requires zero reads.

Keep the simpler control for comparison. The erased intervention tests reliance on a prediction after training. The constant comparison tests a distinct claim about learned routing. Neither establishes that the controller invents its own alternatives.

## Reproduction

Use the original inputs from [joint timing](joint-timing.md) under a GPU lease.

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
python -m experiments.consult_fit --base "$BASE" --predictive "$PRED" --fit "$READ" --out "$OUT/fit"
python -m experiments.consult_eval --base "$BASE" --predictive "$PRED" --fit "$READ" --trained "$OUT/fit" --out "$OUT/eval"
```
