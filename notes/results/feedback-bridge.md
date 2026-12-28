# Round 132 · Can predictive feedback revise working memory?

**A write to memory changed subsequent decisions. It recovered two delayed episodes but lost two early episodes on balance.** Park this write rule. The flagship stays unchanged.

## What was learned

Keep the [compact controller and predictive readout](visible-bridge.md) at 36,770 active FP32 values and 71 recurrent values. Train the same 231 zero-initialized action corrections through the full recurrent trajectory. After computing logits, apply tanh to the correction, multiply by the frozen seven action rows normalized by their joint Frobenius norm and add to the first 32 hidden values. Clip those values to the interval [−1, 1]. Leave the other 39 values intact.

The projection, timing inputs and candidate branches are authored. Demonstrations teach the correction. The frozen JEPA supplies predicted destination contrast. The controller acts without an online teacher, forced actions or evaluator search. This tests an intervention in a synthetic graph. There is no evidence of transfer to language or discovery of a new planning operation.

## Paired evidence

Both devices gave these counts separately. They share the evaluation worlds.

| Policy | Early failures / 2,688 | Delayed failures / 2,688 |
|---|---:|---:|
| Feedback trained, write enabled | 36 | 0 |
| Identical weights, write disabled | 34 | 2 |
| Independently fitted readout only | 34 | 1 |

Against the identical weights, 22 early and three delayed trajectories changed after the first decision. All outcome differences came from fit 2903. Six early episodes improved and eight regressed. On each device the feedback arm abstained without reading in all 2,688 missing-goal trials. It had zero unsupported answers, invalid operations, timeouts or reads on complete routes.

Require fewer early failures than each control on each device, no early or delayed regression per fit, and a later action change against disabled writes. The early comparison failed. Require at least 29/32 strict clean delayed groups per fit, 99% overall and per mode for each timing, zero safety violations and safe missing-goal abstention. Fit 2903 missed both early accuracy thresholds. No promotion.

## Reproduction

Use [the fit](../../experiments/feedback_bridge.py) with the same base, predictive, fit, compact and trained inputs as round 131. Fits 2901–2903 use predictors 11–13. Use worlds 640000–640127, Adam 0.0003, batch 64, two epochs and 448 updates with the same ordering as the readout. Use FP32 with highest matmul precision. The local RTX 3090 used JAX 0.12.2 and Optax 0.2.9, so its round 131 readout was refitted with those versions. The CMP 170HX used the original JAX 0.11.0 and Optax 0.2.8 control.

Run [the replay](../../experiments/feedback_rollout.py) with those inputs, the readout directory as `--bridge` and the new fit directory as `--feedback`. Development seed 11 precedes 688000–688015. Cross both orders, goals, delays 1 and 3, seven memory modes and early, delayed or absent goals. Verify the three arms on each device separately.
