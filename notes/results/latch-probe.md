# J368–369 · Side information fades during recurrence

**First state passed. Echo state and inspection margin failed.** A
threshold on state coordinate 15 after the first frame classified the
side correctly in every test case for all six [frozen fits](echo-latch.md).
At the echo, no fit passed a single joint group with that coordinate
or the inspection margin. Every raw policy got 1,024/2,048 right and
zero joint groups, matching a constant side.

The longest delay was especially revealing. Hold the seed and goal
fixed and reverse the label order. Across connected fits, **762/768**
pairs had exactly equal recorded FP32 values in coordinate 15 at the
echo. Changing a threshold on that value cannot separate those pairs.
The disconnected controls kept the correct ordering in every pair at
all four delays, yet their thresholds failed across different worlds.
The paired test gets to see both alternatives. A deployed controller
has only one.

This narrows the intervention to retention. It does not show that the
whole state lost the information or that calibration in general cannot
help. Next change only the initial side update gate and train it with
the same budget. Keep side encoding and action weights trainable.

## Fresh results

C means connected. D removes the started flag input to the side gate.
The first-state threshold passed all 128 groups at every delay and
jointly for every fit. It ordered all 1,024 pairs correctly per fit.
For the remaining probes, entries below give correct cases out of
2,048, then strictly ordered pairs out of 1,024. The last column
counts exact ties among 256 opposite-side pairs at delay six.

| Fit | Echo cases | Echo pairs | Margin cases | Margin pairs | Ties at six, echo / margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| C 2501 | 1,026 | 769 | 1,025 | 762 | 255 / 256 |
| C 2502 | 1,035 | 771 | 1,024 | 753 | 253 / 255 |
| C 2503 | 1,028 | 770 | 1,024 | 769 | 254 / 255 |
| D 2501 | 1,062 | 1,024 | 1,027 | 829 | 0 / 178 |
| D 2502 | 1,097 | 1,024 | 1,026 | 851 | 0 / 157 |
| D 2503 | 1,066 | 1,024 | 1,026 | 891 | 0 / 121 |

Connected fits had zero complete groups at every delay for both final
probes. At delay one, disconnected fits passed 3, 9 and 3 echo groups
and 1, 0 and 0 margin groups respectively. They passed none at delays
two, three or six. No case landed exactly on its calibrated threshold.

## Calibration and limits

Calibration used seeds 368000–368063 and delays one and three. Test
used seeds 369000–369127 and delays one, two, three and six. Both
crossed the two label orders and the two goals. We used ordinary J361
frames, no stress cases. The midpoint between calibration class means
was fixed across all test delays. Below are thresholds in original
units rounded to six decimals. For both states, smaller predicts side
one in all six fits. For inspection logit one minus logit two, larger
always predicts side one. Ties fail.

| Fit | First | Echo | Margin |
| --- | ---: | ---: | ---: |
| C 2501 | 0.779720 | 0.979897 | −0.107696 |
| C 2502 | 0.757610 | 0.984381 | −0.116450 |
| C 2503 | 0.781542 | 0.981534 | −0.126106 |
| D 2501 | 0.778211 | 0.977511 | −0.108937 |
| D 2502 | 0.754769 | 0.981204 | −0.118139 |
| D 2503 | 0.777841 | 0.979011 | −0.127482 |

Each quantity required every connected fit to classify all four cases
in at least 116/128 seed groups at each delay and all 16 cases in at
least 116/128 jointly. No fit selection. The harness forces replay
through the echo, chooses the observation times and supplies labels for
calibration. Raw success requires every prior action to advance and the
last to inspect the requested side. A probe pass alone cannot show
autonomous use.

The 15,727-entry FP32 models were frozen, with highest matmul precision.
RO02 independently recomputed thresholds, counts, pair rankings and
gates from 15,360 records without rerunning weights. During development
one fixture used seed 1403 with mock weights alongside the intended 1402.
We restricted frame generation to 1402 before scoring. Neither seed
overlaps calibration or test.

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda
orch-res run gpu -- .venv/bin/python -m experiments.latch_probe .data/j365/first .data/j368/eval
.venv/bin/python -m experiments.latch_probe_score .data/j368/eval
```
