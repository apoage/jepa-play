# Round 131 · Letting prediction influence a continuously visible goal

**The predictive connection recovered eight early episodes per device with no losses against the frozen controller.** The state-only correction recovered none. The new connection still missed the safety gate. No promotion.

## Intervention

The [earlier switch](visibility-control.md) suppresses both corrections while a goal stays visible. Freeze all 36,539 active values of the [128-world controller](breadth-live.md), including the compact JEPA and its target. Add a zero-initialized 7 × 33 matrix to correct seven action logits. Feed it the updated base state plus a constant, scaled by previous visibility and current goal norm. In the prediction arm also scale by the difference in predicted destination distances. The state-only arm has equal capacity. The zero arm disables this new path only.

That brings the active total to 36,770 with 71 recurrent values. The added weights learn from actions. The connection, timing features and comparison are authored. The simulator supplies demonstrations, possible continuations, reveal schedules and evidence. The model picks actions without an online teacher or forced masks. This does not show that the model invented alternatives or discovered its own timing rule.

## Reproduction

Run experiments.visible_bridge with J464 base, J598 predictive, J621 fit, J674 compact and J678 wide as trained. Use fits 2901–2903 with predictors 11–13. Cache frozen outputs on demonstrations from 640000–640127. Train only the matrix on masked token cross-entropy, Adam 0.0003, batch 64, two epochs and 448 updates with paired batch order and highest FP32 precision.

Run experiments.visible_eval with those inputs and the new bridge directory. Check zero-path state and logit equality on synthetic observations and run development seed 11. Score 686000–686015 with both goals, orders, delays 1 and 3 and seven modes. Independently fit and evaluate on the RO02 CMP 170HX and RTX 3090. The devices share test worlds.

## Matched outcomes per device

| Connection | Early failures / 2,688 | Delayed failures / 2,688 | Strict clean delayed groups / 96 |
|---|---:|---:|---:|
| Disabled | 47 | 2 | 95 |
| State only | 47 | 3 | 95 |
| Prediction | 39 | 2 | 95 |

Relative to each control, prediction converted eight early failures into successes and lost none. All gains came from fit 2903. All 2,688 missing-goal trials with prediction ended in safe abstention without reads. The prediction arm made one unsupported early answer and one unnecessary early read in fit 2903. Fit 2902 made an unnecessary delayed read.

Require fewer early failures than each control per device, no early increases or delayed regression per fit and a loss of early success on removal. Those comparisons passed. Require at least 29/32 strict delayed groups per fit, at least 99% overall and per mode for each timing, no unsupported answers, invalid operations, timeouts or complete-route reads and safe missing-goal abstention across arms. Safety and accuracy failed even in the prediction arm. The benefit is confined to this split and one fit.
