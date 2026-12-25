# JEPA rollout failures, collapse limits and next J171 diagnostic

Reading review, 2026-12-25. The table records the sections reviewed. The proposed experiment is our interpretation of the evidence.

## Papers and sections read

| Paper | Date, pp. | Read (PDF-verified) | Not read |
|---|---|---|---|
| [LeWM 2603.19312v3](https://arxiv.org/abs/2603.19312v3) | 2026-06-03, 28 | Sec. 1-6, App. A-I (pp. 1-28) | None |
| [SCALE 2608.16287v3](https://arxiv.org/abs/2608.16287v3) | 2026-10-06, 19 | Sec. 1-7, App. A-E (pp. 1-19) | None |
| [iKCE 2607.05966v1](https://arxiv.org/abs/2607.05966v1) | 2026-07-07, 9 | Sec. I-V, App. A-C (pp. 1-9) | None |
| [Chen 2612.26987v1](https://arxiv.org/abs/2612.26987v1) | 2026-12-16, 28 | Sec. 1-9, App. A-G (pp. 1-28) | None |
| [SADL 2611.21596v2](https://arxiv.org/abs/2611.21596v2) | 2026-12-17, 49 | Sec. 1-5, App. A-E.3.2, I.1-I.2 (pp. 1-32, 44-45) | App. E.3.3, F-H, I.3-I.6, J |

## Why J171 missed its timing target

[J171](../results/latent-time.md) trained a 16,704-parameter predictor on single transitions. For a fresh start it predicted eight successive states. The evaluator chose the time whose prediction was closest to a given future state. It selected all 768 early times correctly and 699 of 768 later times. Seed 171 got 227 of 256 later times right, four short of the required 231. The pooled mean squared error grew about 877-fold between steps one and eight, calculated from the [saved summary](../results/latent-time.json).

There are two distinct ways the model could lose a late answer. Its prediction could move away from the set of valid states and incur a large distance penalty even if the underlying position is good. Alternatively, feeding that prediction back into the next step could change the subsequent trajectory. Separating those mechanisms is the next useful test.

## What the papers establish

**Planning depends on the ordering of candidates.** [SCALE, theorem 5.1 and table 3](https://arxiv.org/pdf/2608.16287v3) separates distance calibration from rollout error and tests candidate rankings directly. On Push-T, the auxiliary regression model had slightly lower rollout error than SCALE (0.0269 versus 0.0277), but lower Kendall rank agreement (0.7576 versus 0.7857). These are averages over 20 starts. For J171, each candidate is a time on one trajectory. We can compare the ordering of eight distances with the simulator's ordering. That adapts the paper's measurement to a different task. Even high rank agreement can hide a swap at the very top, so keep exact timing accuracy as the primary outcome.

**The state representation matters.** [LeWorldModel, sections 3.1–3.2 and 4.2](https://arxiv.org/pdf/2603.19312v3) predicts future latent states under actions and compares predicted terminal states with a goal. The authors suggest the low intrinsic dimension of Two-Room may make an isotropic Gaussian prior difficult to match. They present this as a possible explanation. J171 uses a fixed map of two angles to four sine and cosine coordinates, then embeds those coordinates in 64 dimensions through a matrix $Q$ with orthonormal rows. This preserves Euclidean distances between the four features, up to numerical precision. It does not imply equal spacing between successive times or preserve every possible task metric. Forcing variance in all 64 dimensions would conflict with this target geometry.

**A healthy projection can hide a failing encoder.** [SADL, sections 3.1 and 4.2, tables 1 and 13](https://arxiv.org/pdf/2611.21596v2) investigates rank loss upstream of a BatchNorm projector. In a paired ten-seed LeWM audit, its added encoder penalty reduced the reported paired rank drops from five to zero. The encoder and projector must be measured separately when we train both. J171 has neither a learned encoder nor a BatchNorm projector. Its 60 unused dimensions are expected by construction.

**A variable code may still discard the relevant feature.** [Chen, theorems 1 and 9](https://arxiv.org/pdf/2612.26987v1) constructs a finite problem where all global minimizers of the stated objectives encode only the background factor. Task accuracy drops from 99% with the input to 1% with the optimal code. The action-conditioned construction also loses control-relevant information. These are counterexamples under specified population objectives. They do not diagnose a particular trained network. The J171 angle pair is recoverable from the observation modulo a full turn. In the separate text experiments, [agreement across steps](../results/step-disagreement.md) missed 1,039 of 1,040 errors and [margin movement](../results/margin-motion.md) caught fewer than a shuffled control at the same budget. Neither experiment localized the failure to the encoder.

**Test sensitivity to changes that matter.** [Imagined Rollouts, section V and appendix B.2, table III](https://arxiv.org/pdf/2607.05966v1) compares a DreamerV3 model with a physical simulator as friction changes. In the domain-randomized comparison, the model's slope interval includes zero while the simulator's does not. The difference between slopes remains uncertain. Limited history can make the friction regime difficult to observe. For future action tests, hold the initial state fixed and change only the proposed action. Compare the predicted change with the simulator's change. J171 has no action input.

## Proposed experiment

This is our proposal. No intervention has been scored. The [J171 script](../../experiments/latent_time.py) saved squared distances and errors. Those arrays support a ranking audit but cannot recover the direction of each error. The weights were not saved. Repeat the original training once per seed (171, 172, 173) under the GPU lease. Freeze each predictor and require the original per-query choices and split checks before interpreting any intervention.

1. Reproduce the original 64-dimensional rollout and score.
2. Keep the same rollout and project each prediction with $P=Q^\top Q$ only for scoring. For a valid goal $g$, the original squared distance equals $\|P\hat z-g\|^2+\|(I-P)\hat z\|^2$. Measure how much of the late error came from the second term.
3. Project after each prediction before feeding it back. Compare against scoring-only projection to isolate the effect of altered feedback. Both projections use privileged simulator geometry. Neither enforces the two unit-circle constraints inside the four-dimensional subspace.

Require at least 734 of 768 later times correct and at least 231 of 256 on seed 171 for a scoring-only recovery, plus more than half of step-eight squared error outside the subspace. For a feedback effect require at least half the remaining late errors removed on net relative to scoring-only projection, with at least one fewer error and at least a twofold reduction in step-eight MSE relative to scoring-only projection. Report paired gains and losses, early regressions and rank agreement. If neither condition holds, leave the mechanism unresolved. A projection effect alone cannot identify a particular layer as its cause.

Only after this diagnostic should we select a training change. Reserve fresh seeds 174–176 for evaluation of any proposed fix. The next planning milestone is predicting the consequences of alternative actions and choosing one offline, with a shuffled-action control. Language transfer and visual expression require separate integration tests.
