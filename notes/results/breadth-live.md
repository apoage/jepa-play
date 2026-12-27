# Round 129 · More worlds at the same update budget

**Training on 128 worlds instead of 32 reduced early and delayed failures from 74 to 45 on each device.** Fit 2903 still gave two unsupported answers and read twice on complete routes during early trials. Fit 2902 already made zero errors, so the required strict improvement on every fit also failed.

## Live replay on each device

| Fit | 32 worlds, failures early + late | 128 worlds, failures early + late | Strict delayed clean groups, 32 → 128 worlds |
|---|---:|---:|---:|
| 2901 | 0 + 2 | 0 + 0 | 32 → 32 |
| 2902 | 0 + 0 | 0 + 0 | 32 → 32 |
| 2903 | 69 + 3 | 43 + 2 | 29 → 30 |

Each fit faced 896 episodes per timing. The original [J641](joint-timing.md) matched the 32-world failure counts and strict totals. Erasing prediction contrast after wider training left zero strict groups for each fit. Both devices used the same worlds. Repeated counts do not establish equivalence.

## Reproduction and decision

Run experiments.breadth_fit with J464 base, J598 predictive, J621 fit and the [J674 augmented predictor](compact-live.md) as compact. Swap predictor and target before supervised training. Keep 36,539 active entries and 71 recurrent values. Train on consecutive worlds from 640000, 32 for eight epochs or 128 for two. Use fits 2901–2903 paired with 11–13, Adam 0.0003, batch 64, 448 updates and highest FP32 precision. Freeze predictor, target and alignment. The harness supplies demonstrations, visibility, comparison features and evidence. The controller chooses actions live without teacher inference.

Run experiments.breadth_live with the same inputs plus J641 trained and the new breadth directory. Replay 679000–679015, both goals and orders, delays 1 and 3, seven modes. Independently fit and evaluate on RTX 3090 and CMP 170HX.

Require each wide fit on both devices to reach 29/32 strict delayed clean groups, gain 15 over erased, succeed on at least 99% overall and per mode for both timings, make zero unsupported answers, invalid actions, timeouts or complete-route reads and safely abstain without reads when the goal never arrives. All passed the strict and absent checks. Fit 2903 missed early safety and accuracy and delayed per-mode accuracy. The separate breadth claim required fewer failures per fit than narrow with no regression against J641. Keep this as a candidate for testing the training objective. No promotion.
