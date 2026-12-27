# Round 128 · A smaller predictor inside the live controller

**Both compact swaps preserved all 96 strict clean delayed groups per device.** Erasing prediction contrast left zero. The same third fit failed 45 of 896 early episodes with each predictor. The integrated gate failed, and the wait augmentation showed no advantage on this measure.

## What runs

Freeze the [joint controller](joint-timing.md) including its 462-entry readout. Replace the [raw outcome predictor](predictive-choice.md) and its EMA target together. The recurrent state shrinks from 145 to 71. Active FP32 entries fall from 84,269 to 36,539, counting 15,727 base, 16,094 online predictor, 4,256 target and 462 readout. This excludes the unused classification head. The simulator supplies visibility, actions available in the world and evidence. The policy uses prediction comparisons to select actions without a teacher or evaluator search. This tests live retrieval in a synthetic world. It does not show learned timing discovery or free-form planning.

## Reproduce

Run experiments.compact_raw with --out pointing to a fresh directory. Train width 38 on worlds 598000–598511, canonical layout, delays 1 and 2, fits 11–13, highest FP32 precision, Adam 0.001, 1,500 batches of 128. Compare plain with the [two extra neutral observations](wait-training.md) for delay two. Match batch hashes. Extra active steps cost computation.

Run experiments.compact_live with --base J464, --predictive J598, --fit J621, --trained J641, --compact the previous output and --out a fresh directory. Pair fits in order with 2901–2903. Evaluate worlds 675000–675015, delays 1 and 3, both orders and goals, seven modes. Each schedule has 2,688 episodes per device. The RTX 3090 and CMP 170HX independently fit the same seeds. They reuse test worlds.

## Decision

Require each augmented fit to reach 29/32 strict clean delayed groups, lose at most one versus J598 and gain at least 15 over erased. Every fit scored 32, 32 and 0 respectively. Plain also scored 32, missing the required three-group augmentation gain. Require early and delayed success of at least 99% overall and per mode, zero unsupported answers, invalid actions, timeouts and complete-route reads, and safe abstention without reads for absent goals. Augmented passed delayed and absent checks. Fits 2901 and 2902 passed early. Fit 2903 reached 851/896 early and missed both success thresholds despite zero counted safety violations. Both devices agreed. Keep the compact candidate for adaptation without promoting it.
