# What could a 32-coordinate Knot inherit?

27 December 2026 · J539 literature scout and independent source checks. These are readings of reported experiments. We have not replicated either paper.

## Translated state or reusable operation?

[Plato’s Key v1](https://arxiv.org/html/2612.33762v1), sections 3–4 and appendix B, aligns paired activations with centering, a semi-orthogonal map and norm adjustment. The recipient finishes the computation. The authors report median cross-model accuracy of 40.3%, within-model accuracy of 56.5% and median retention of 72.5%. The last statistic is computed across pairs. Dividing the two marginal medians answers a different question.

Two conditions matter here. Fitting examples favor facts both models can already answer. The low-rank experiment reconstructs a recipient-width state after compression. Even the reported 88.6% retention at 256 components leaves the recipient transformer doing work. A sequence of translation maps also differs from a recurrent policy choosing its next action. See the [earlier reading](weight-space-and-transfer.md).

[One Adapter Pair per Model v1](https://arxiv.org/html/2608.09521v1), sections 3–5 and appendix table 13, uses shared activation coordinates with model-specific adapters. The authors split documents to avoid reusing prefixes and screen candidates using held-out retrieval above 50% among 4,096 options. They retain five models. This selection matters. A new small recipient may fail the compatibility screen. Measure representation matching and behavioral interventions separately, and publish failures before narrowing the model set.

## Decisions for the experiment

- Use the [frozen export](../extraction-feasibility.md) to test whether a small code retains lexical type information. Exclude overlapping subwords. Price the codebook separately.
- To test an operation, capture a state before and after a single changed fact or action. Hold out entire world families and answers. Include a no-change prediction, shuffled intervention pairs, matched random maps, and a directly written update. Match output scale. Measure the effect of replacing the predicted state on the subsequent decision.
- For control, reverse familiar associations in paired worlds. Keep observations, deployment costs and training schedules identical. Require the core to choose the action and stopping time. Remove the teacher and disconnect memory. Check longer trajectories for instability and count unsupported answers.
- A training-only alignment head still consumes supervision and compute. Report those costs even if it is discarded. The current [policy](../../jepa_play/policy_step.py) reserves comparison rows. Overwriting them would confound transfer with removal of an authored operation.

No study here establishes that a Glimmer embedding offset can replace an internal action. Whether a learned or directly extracted update can be reused at unfamiliar depths remains open.
