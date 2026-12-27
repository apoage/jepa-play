# Round 111 · A recurrent JEPA chooses from a late goal

On each of the RTX 3090 and CMP 170HX, the model matched both predicted destinations and chose the correct action in **384/384 strict groups**. The supervised classifier chose correctly in **373/384**. The JEPA received no correct-choice labels. Both models saw a supplied approach to a fork. The result supports learned action-specific recall. A simple copy rule solves this environment too.

## What learned

The online encoder maps 32 values through a 64-wide GELU layer to a normalized 32-vector. A width-112 GRU integrates the masked history. Two action-specific projections plus a shared projection predict the leaf after the chosen inspection and two fixed inspections. Targets come from a stop-gradient moving average of the observation encoder (decay 0.99). The objective is latent MSE plus 0.1 times SIGReg on online leaf encodings with 32 directions. The choice uses the nearest predicted vector to the target-encoded late goal. The supervised control trains its own encoder and GRU with a nonlinear goal-conditioned classifier using action cross-entropy.

The shared architecture stores 68,530 online FP32 values and 4,256 EMA values per checkpoint. The encoder has 4,256 entries and recurrence 48,720. The **63,824** active predictive values include the 10,848-entry predictor. The **57,682** active supervised values include the 4,706-entry classifier. Each checkpoint also contains the unused comparison head. Predictive choice needs the EMA encoder at inference. This comparison matches history, initialization, batches and updates. Active counts, losses and the supplied goal comparison differ.

## Frozen protocol and results

Use the [README commands](../../README.md#how-the-predictive-model-works) and run `python -m experiments.predictive_integrity --root .data/knot` on the resulting directories. FP32 highest, Adam 0.001, 1,500 steps, batch 128 with replacement, initialization seeds 11, 12, 13. Fold zero-based step into seed + 1000. Train on 598000–598511, canonical delays 1 and 2. Test 599000–599031, both layouts. The displaced history moves the first neutral vector before the start. All policies run without teacher or store.

Each cell requires both orders of the same world and both actions for matching or both goals for choice. Ties lose. Counts below are per seed in order, identical across machines. The same 32 test worlds recur throughout.

| Delay | Layout | JEPA match | JEPA choice | Supervised choice |
|---|---|---|---|---|
| 1 | Canonical | 32/32/32 | 32/32/32 | 32/31/31 |
| 1 | Displaced | 32/32/32 | 32/32/32 | 32/31/29 |
| 3 | Canonical | 32/32/32 | 32/32/32 | 31/31/31 |
| 3 | Displaced | 32/32/32 | 32/32/32 | 31/32/31 |

Every fit cleared the predeclared 29/32 at delay 1 and 26/32 at delay 3 on both measures and layouts. Averaging the two predictions and reversing their action assignment each scored zero throughout, clearing the required 15-group margin. Averaging forces choice ties. Minimum centered covariance effective ranks were 10.49 target and 10.39 predicted (floor 8), with mean coordinate standard deviations 0.909 and 0.893 (floor 0.1). Replayed both audit arrays independently for the strict counts and checked group completeness and finiteness.

## Limits and decision

Python executes the common approach, supplies two action alternatives, fixes continuation and identifies when to compare. Goals are the same two leaves, so matching and choosing test opposite directions of one distance table. The [generator](../../experiments/memory_world.py) copies the two previews into the leaves. A post-run check confirmed exact equality on every audit row. Saving the two vectors after the known start marker and comparing them with the goal suffices. The supervised difference is descriptive and cannot establish general superiority.

Keep this predictor as a candidate for live integration. The [16K controller](shifted-start.md) acts throughout an episode and can make unsupported answers. Its group scores are not directly comparable. Test a consequence that differs from its preview before scaling this saturated task. Autonomous timing, retrieval, safe abstention and expression still need joint testing.
