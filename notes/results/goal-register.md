# Round 134 · Learning when to use a remembered goal

**The controller followed a one-tick correction in 725/768 trials on each device.** Always supplying the latest goal solved 268. Removing the register path solved none. The new controller still fails the promotion gate.

## What moved into the weights

The [register](../../experiments/goal_register.py) copies the latest nonzero goal into 32 persistent values. This replacement rule is authored. The original controller and JEPA remain frozen. A sigmoid of the current 32 observation coordinates, the prior 32 policy coordinates and a bias controls how strongly the register influences both the controller and its visibility features. Those 65 weights learn from actions. They receive no step index, branch label, target gate or future observation.

The model now has 36,604 active FP32 values and 103 state coordinates. No teacher runs. The environment supplies a graph, previews, goal timing and evidence. This does not show that the model learned what to remember, recognized a hidden correction, or developed general planning.

## Paired results

Both the local RTX 3090 and the RO02 CMP 170HX gave these totals separately, using the same worlds. A group requires both orders, both final goals and both confirmation and replacement to succeed, including the first branch inspection.

| Access to the register | Confirmation / 768 | Correction / 768 | Strict groups / 192 | Timeouts / 1,536 |
|---|---:|---:|---:|---:|
| Learned | 741 | 725 | 155 | 14 |
| Always exposed | 744 | 268 | 25 | 0 |
| Current observation only | 0 | 0 | 0 | 0 |

The learned controller solved 376/384 correction episodes at delay one and 349/384 at delay three, a delay excluded from gate fitting. The corrected and confirmed signal lasted one tick. Continuing to show it produced the same totals for learned access. This is transfer across delay in the same graph family. The old controller was trained on other tasks and the timing of the correction was fixed.

**A missing goal and a missing update have different consequences.** With no goal ever shown, learned access abstained safely without reading in 768/768 episodes. When the initial goal was visible but the update was erased, the policy made 741 unsupported answers in 768 replacement episodes. The erasure makes the two final goals observationally indistinguishable given the same initial goal. Correct recovery cannot be expected, and the experiment provided no signal warning that a correction was due. A deployment protocol would need to make uncertainty observable.

## Decision and reproduction

Require 29/32 pulse groups per fit and delay, at least 15 more than erased and each control, at most one below sustained, safe abstention for every never-visible goal and no unsupported answers, invalid steps, timeouts or reads on pulse or sustained. Learned pulse counts for delays one and three were 32/29, 31/29 and 25/9 for fits 2901, 2902 and 2903. The first fit gained only seven groups over always at delay one. The third missed both floors. Both visible schedules had 14 timeouts each. Keep the mechanism as a challenger.

Use [register_fit](../../experiments/register_fit.py) with the five [round 131 inputs](visible-bridge.md). From 640000–640127 take early examples across all seven modes and delays one and two. Keep the first goal for confirmation or swap its first two ticks with the paired opposite goal for revision. Expose the final goal on tick two and hide it afterwards. Fit the zero-initialized gate on 14,336 demonstrations with valid-token mean cross-entropy, four epochs, batch 64, Adam 0.01 and 896 updates per fit, FP32 highest. An empty-register gradient guard was added after fitting. Training examples always start with nonzero goals. The guard preserves forward values.

Run [register_live](../../experiments/register_live.py) with the same inputs and the fitted directory as `--register`. Use development seed 11, then 697000–697031 with both orders, goals, delays one and three, offline complete only, following the [correction protocol](goal-pulse.md). Erased and never-visible are separate controls.
