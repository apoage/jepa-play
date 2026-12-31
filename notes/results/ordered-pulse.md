# Round 191 · Changing the answer did not require a sequence of interventions

The 8B teacher switched to the alternative answer on **140 of 256** fresh bindings after three ordered interventions. A single addition at the end also switched 140. Reversing the interventions switched 138. These aggregate counts do not imply identical examples. They fail the required margin for a claim about order. Neither nominated sequence qualifies for transfer.

| Teacher | Original rows / groups | Unrelated swap rows / groups | Ordered | Reversed | Once at exit | Other token | Unrelated pulses |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 4B Instruct 2507 | 251 / 60 | 252 / 61 | 0 | 0 | 0 | 0 | 0 |
| Qwen3 8B | 253 / 62 | 253 / 61 | 140 | 138 | 140 | 0 | 1 |

Each number in the five intervention columns counts a strict preference reversal among initially correct answers, divided by all 256 for the gate. There were 64 groups of four. Each teacher lost one originally correct item when we exchanged unrelated records. There were no unmatchable pulse norms. Original and unrelated runs needed 90% correct and 75% complete groups, with at most one percentage point of original successes lost. We required at least 52 ordered switches and 39 more than every alternative. Scoring uses two next-token logits. It does not assess generation.

## How we chose a window

Use only the [development recordings](dense-cues.md) and their four-item grouping. Keep the final key and separator as separate positions. At each position and depth subtract the training-half mean state. For three consecutive changes record three jointly normalized lengths and three pairwise direction cosines. Compare Euclidean distances to the median descriptor for the correct order and the nearest of five reordered alternatives. Rank by the median over 16 groups of the mean distance advantage. Freeze one window per donor, using earlier depth and then the key for ties. Require positive median advantage and at least 12 wins on the remaining 16 groups.

Both chosen windows won 16 of 16 held development comparisons. A disjoint nearby window against the same reference won zero. The 4B sequence started at the embedding output on the key, the 8B sequence after block 23 on the separator. An ordered change in typical magnitudes across depth could produce that pattern. Development geometry alone is insufficient.

## Causal test

Use seed 971001 with six records and fresh prompts. Take the difference between the residual changes for two versions of the same prompt with the answer bindings swapped. Start from the original full boundary. After each of the next three blocks add the corresponding difference at just one token. All subsequent blocks consume the changed state. Controls reverse the three pulses, sum them once at the exit, shift them to the adjacent position, or derive pulses from swapping the last two unrelated bindings and match each norm. Zero pulses reproduced original logits exactly on every input. Both first-prompt full vocabulary reference errors were zero.

This is a test of dependence on order for the selected perturbation. An injected difference may carry answer content, and earlier injections have more blocks left to affect. We retire this selection rule. These results leave other possible mechanisms open.

**Scope after review.** An independent check reproduced the switch counts. A norm match does not control direction or the distribution of intermediate states. Switches can concentrate within a few templates. This test rules out the stated margin for the selected windows only. No transfer was tested.

## Reproduce

From the same verified model layout as round 190, run nomination on each development file and use its chosen start and position. Use an exclusive lease for inference. The 4B settings are 0 and 0.

```bash
python -m experiments.path_nomination DEV/boundaries.npy nomination.json
python -m experiments.cue_intervention --model Qwen3-8B --root ROOT \
  --manifest Qwen3-8B.sha256 --start 23 --pos 1 --output NEW_OUTPUT
```
