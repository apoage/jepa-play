# What teaches an action in INTACT

Reading note, 2026-12-26, for learned [Gate B](../../ideas/10-research-path.md) control before designing a predictive loss. Source [INTACT 2607.26056v2](https://arxiv.org/abs/2607.26056v2) (2026-12-03, 15 pp., read Sec. I-V, App. A-L, none unread) is separate from our [knot](../../ideas/09-the-knot.md) and [weight-space](../../ideas/11-weight-space-programming.md) hypotheses.

## Decision and attribution

A forward predictor learns what follows a supplied action. If its loss bypasses
the action logits, there is no gradient for the action readout. INTACT gives
that readout a separate training signal. This distinction matters for our
[recurrent policy](../../experiments/recurrent_policy.py).

- **Prediction.** Equation 1 in section III-A trains on action-conditioned
  latent transitions with a regularizer. This supplies a model of consequences.
- **Action supervision.** Equations 2–4 train one Gaussian operator with
  expert action blocks, conditioning on local transitions and on goals.
  The goal encoding is detached for the goal call. Section V notes that the
  demonstrations were successful and lacked explicit recovery examples.
- **Shared encoder.** Table III reports five-epoch macro success of 68.19%
  with local intent only, 84.92% with goal intent only and 91.22% with
  both. These comparisons concern objectives with action labels. They do
  not isolate the effect of adding predictive training to pure imitation.
  Section III-D retains per-task modules and known domain indices.

## Costs and limits

Tables I and II report 95.61% macro success for Direct on task-specific
models with zero search candidates. Guarded A reaches 96.58% using 384
candidate slots. Pure CEM uses 9,000. These numbers measure different
inference procedures. Section IV-A and Appendix C report 18.03 million
backbone and 2.91 million operator parameters. Neither an epoch count
nor latency on the authors' machine predicts our compute budget.

## Transfer limits for Gate B

A rooted branch can look identical before and after restoring a bookmark.
An instantaneous displacement cannot distinguish those histories. Save and
abstain can leave the cursor in the same position while achieving different
things. A terminal goal vector is also a poor description of missing evidence.
We need to measure recovery and stopping explicitly. See the [earlier
analysis](rollout-failures.md). No conclusion follows about whether other
forms of predictive learning could develop control.

## Recommended discriminating comparison

Run one matched-budget test on the unchanged 15,694-parameter cell over paired immediate, return and abstention worlds (no pilot data). Match scripted-backtracking episodes across all strata, optimizer updates and autonomous action budget across three learned arms plus fixed-route and scripted-solver controls.

1. **Predictive pretraining with a supervised probe.** Train the recurrence on next-observation and outcome prediction, freeze it and fit only the six-logit readout within the matched update budget.
2. **Imitation-only.** Optimize the 15,694-parameter policy end-to-end by cross-entropy on six-operation demonstrations.
3. **Joint prediction and imitation.** Add a training-only next-outcome head on `inspect` and `restore` steps to Arm 2 at matched updates, discarding it at inference so deployed size stays 15,694 weights.

Keep prediction targets separate from action labels. Count auxiliary parameters and training FLOPs. An outcome classifier alone is not a JEPA objective.

Compare paired stratum accuracy, wrong confident answers and counterfactual flips under goal or edge swaps on unseen layouts. Retain the predictive auxiliary only if Arm 3 beats Arm 2 at matched budget on held-out pairs and counterfactual flips.
