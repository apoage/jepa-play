# When action prediction identifies consequences

Reading note, 2026-12-26, for [Gate B](../../ideas/10-research-path.md) control before proposing a partial-observation JEPA loss. Source [A²-JEPA 2612.28528v1](https://arxiv.org/abs/2612.28528v1) (2026-12-17, 17 pp., Sec. 1–7 read, no appendices, none unread, PDF-verified) is separate from [knot](../../ideas/09-the-knot.md) and [weight-space](../../ideas/11-weight-space-programming.md) proposals.

## Decision

Deterministic demonstrations alone leave unobserved action effects unidentified without additional assumptions. Propositions 3.1 and 3.2 bound the possible predictive benefit in low-variance directions under the assumptions below. The authors increase variation by perturbing commands and logging executed actions.

A²-JEPA discards its inverse-dynamics head and plans toward goal images with external cross-entropy search (Eq. 2, Table 1, Sec. 6.2). Its results leave autonomous selection open. Our [recurrent cell](../../jepa_play/recurrent.py) currently uses demonstration labels for selection. Other sources of policy learning remain possible.

## Reported findings, assumptions and attribution

- **Demonstrations and prediction.** Across seven Meta-World tasks, expert conditional action variance is 0.019–0.066 (Sec. 3.2). LeWM with forward MSE and SIGReg (Eq. 1, Table 1) gets 23.9% shifted-goal success versus 21.2% random (Table 2). State WM gets 42.2% on Push and 40.3% on Drawer (Table 3), and 750–6,000 Push and Drawer expert episodes stay flat (Sec. 5.2, Fig. 7a).
- **Intervention data.** Clipped Gaussian noise (1.5x expert std) logging executed actions (Eq. 4, Table 1) lifts variance to 0.923–2.061 (Sec. 3.3) and shifted success to 45.4% (Table 2). Substituting expert commands on identical trajectories (DART, Sec. 5.2, Fig. 6a) cuts Push and Drawer shifted success with IDM from 84.6% and 89.2% to 28.6% and 21.8%. Open-loop sources generally hurt base goals and Bin-pick (Fig. 6b).
- **Inverse dynamics.** Forward MSE and per-frame SIGReg can tie on retaining versus dropping action responses (Ex. 6.1, Sec. 6.2). On Window and Door-lock, excitation alone collapses shifted success to 18.3% and 14.4% (Table 2), magnitude ratios to 0.18 and 0.14 (Sec. 5.1) and action probe R² to 0.00 (Fig. 5c). A discarded two-frame IDM head on executed actions (Eq. 5, Table 1, λ=30) adds no expert gain (23.6%, Table 2) yet lifts excited shifted success to 71.9% and base to 84.2% (Table 2). Frozen-encoder transfer localizes this to the encoder (Sec. 5.1, Fig. 5a), beating FiLM, pixel reconstruction and temporal regularization on Window (Fig. 5b).
- **Harness planning and action supervision.** Main results use CEM (300 candidates, 30 iterations, Table 1). Excitation lifts four MPC optimizers yet lowers learned policy INTACT on Drawer from 56.1% to 48.1% (Table 3), separating executed-action dynamics from intended-action supervision.
- **Assumptions.** Theory assumes finite second moments, fixed encoder (Prop. 3.1) and conditional-mean alignment (Prop. 3.2, Sec. 6.1–6.2). Experiments assume continuous visual motion, an online expert (Sec. 7) and a reachable goal image (Eq. 2).

## Transfer limits for our 32-state controller

- **Action coverage.** The [script](../../experiments/control_traces.py) is deterministic given its full state and inputs. Restricted observations can alias histories, so measured action variance given one frame may be positive even without interventions.
- **Random identities.** An independent unobserved non-goal vector has zero mean. That argument excludes goals, revisits and previewed destinations. [J267](../results/learned-choice.md) found degraded performance with joint prediction, without isolating the cause.
- **Inverse dynamics.** With [restricted inputs](../../experiments/branch_clock.py), two fresh exchangeable non-goal children reached from the root look alike in distribution. Their vectors alone cannot identify the branch on new graphs. Raw last-action fields would leak the label. The restricted view also aliases a save and a return at the root.
- **Stopping.** [J271](../results/first-divergence.md) found 2,256 of 2,381 failed training episodes bypassed ANSWER. [J273](../results/comparison-features.md) subsequently improved stopping using fixed comparisons and imitation.

## Proposed adaptation and bounded test

This adaptation is our proposal. No loss-only rerun on J264 traces is justified. J273 now provides a stopping baseline for a future bounded test. Collect off-script intervention traces on seed 1201 worlds (wrong branches, extra saves, early or invalid returns) logging executed actions separately from recovery targets. On the 15,694-parameter cell at matched updates, compare fixed-side and scripted controls with three learned arms.

1. **Deterministic imitation.** Cross-entropy on J264 traces.
2. **Cheaper control.** Pure imitation on recovery targets with zero auxiliary weights or dynamics loss.
3. **Invariant consequence auxiliary.** Arm 2 plus a discarded head from step state and executed action predicting trace-derived invariant outcomes (restricted outcome, cursor-changed, saved-match, goal-match), omitting raw vector regression and root two-frame IDM.

Evaluate frozen probes on unseen identities. A probe gain without a policy gain supports representation learning only. Require Arm 3 to beat Arm 2 across fit seeds on held-out paired goals before adopting it for control. If Arm 2 saturates, the comparison lacks headroom.
