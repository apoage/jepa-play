# Round 183 · Predicting the cost of skipping an observation

The [planner's two-weight reader](check-move.md) still asked for a full refresh after **every move**. Replacing the cost objective with regression did not save a single read against the earlier reader on paired worlds. We are setting this design aside.

| Slots | Correct stops, normal / first move dropped, out of 512 | Reads across both conditions | Fixed rule reads |
|---|---|---:|---:|
| 3 | 512 / 512 | 1,194 | 344 |
| 5 | 512 / 512 | 2,036 | 384 |
| 8 | 512 / 512 | 3,380–3,384 | 384 |
| 16 | 512 / 510–512 | 7,172–7,188 | 384 |

The three fits achieved the same success counts as always refreshing, blinding the sensor, shuffling the training targets, the original reader and a fixed disagreement threshold of 0.002. Without a refresh the controller recovered zero attempted misses. At 16 slots seed 13 timed out twice with the failed first move, even with a refresh. No fit stopped in a wrong state when provided with these refreshes.

The input was the mean squared mismatch between a predicted pair and its noisy projected observation. The target was the true full-pair distortion minus the read cost of 0.1. Mean squared training error across the 512 examples was 0.296, 0.298 and 0.296 respectively. The learned zero crossings were −0.024, −0.030 and −0.021. A squared mismatch is always nonnegative. Every successful command is therefore charged a read, even with a perfect prediction. A lower numerical training loss alone would say little about correct decisions at this boundary.

The nine primary cells through eight slots required every [round 182 criterion](check-move.md) plus at least 40% fewer reads than the previous trained gate at equal or better completion in both conditions. All nine failed. The two candidate states before and after the action are already available to the model. The next question is whether it can revise its belief directly using that evidence.

## Reproduce

Use the round 182 operator, head, training examples, projection, shuffle, seeds 11–13, optimizer, batch size, steps and precision. Run `python -m experiments.distortion_fit NEW`, then `python -m experiments.check_move OPERATORS HEADS NEW OUT --prior OLD` with the original round 182 reader directory. Under a GPU lease run development with `--dev` first and choose another fresh directory for primary. World seeds are 933500 plus slot count and noise seeds are 933800 plus slot count. No teacher or external fact store runs.

The first primary evaluation stopped at the second size because a trace overwrote the seed variable. It saved no primary results. We separated the variable names, added a multi-size regression test and repeated evaluation on the unchanged weights and seeds. Independent replay reproduced every count and gate decision.
