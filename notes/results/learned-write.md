# A learned scalar write recovers delayed choices with a fixed comparison

**Pass on this synthetic task.** Across both runs, 378/384 late groups succeeded. Constant, erased and reversed controls each solved zero late groups. The original controller can supply a state-dependent write signal without explicit phase pulses. The experiment leaves open whether this signal depends on fixed preview timing.

## Learned and supplied computation

Use the [frozen dense policies](vector-cell.md), rotated 2901–2903 from each device. Replace the [authored timing circuit](contrast-cell.md) with one [scalar writer](../../experiments/learned_write.py). At each observation, add the current 32-vector to an initially zero accumulator with coefficient half the tanh of an affine projection of the previous base state. No clipping. Only this projection's 32 weights and bias learn. Each checkpoint contains 15,727 frozen base values, 33 trainable values and 32 extra fixed zeros for the 64-dimensional initial state. All base arrays were checked against their original checkpoints.

The supplied read still dots the accumulated vector with the goal, multiplies by 128 and a fixed landmark gate, and adds opposite bonuses to the branch logits. The state transition does not learn this comparison. The constant control trains the same parameterization but always sees the initial base state and thus can express only one coefficient per fit. Reverse negates the learned writer's read bonus. Erased removes it. A scripted preview buffer is sufficient. The [live policy](../../experiments/write_live.py) chooses actions, while Python provides the worlds, observation schedule, supervised trajectories and scoring. No teacher, external memory or candidate enumeration. The detached visual latent excludes the accumulator. Expression and retrieval retention were not measured.

## Protocol and gate

[Fit](../../experiments/write_fit.py) each writer from zeros using only valid-step action cross-entropy, full batch Adam 0.01 for 250 updates, FP32 highest, seeds 584000–584063 with delays one and two. No timing targets. The goal corresponds to one preview's destination. Test offline complete worlds 585000–585031 at delays one and three. Each group requires both orders and both goals to succeed. The six fits repeat the same test worlds. They are not six independent samples of worlds.

Every normal fit must pass at least 29/32 early and late groups at delay one, 26 at three, beat each control by at least 15 late groups per delay, have zero unsupported answers and timeouts and always abstain explicitly without invalid actions or reads when goals are absent. Require at least 120/128 late correct fork choices including the approach and at most eight reversed.

## Live results

| Device | Delay | Early groups / 96 | Late groups by fit / 32 | Late fork / 384 | Reversed fork / 384 |
|---|---:|---:|---|---:|---:|
| RTX 3090 | 1 | 96 | 31, 31, 32 | 382 | 1 |
| RTX 3090 | 3 | 96 | 31, 32, 32 | 383 | 0 |
| CMP 170HX | 1 | 96 | 31, 31, 32 | 382 | 1 |
| CMP 170HX | 3 | 96 | 31, 32, 32 | 383 | 0 |

All arms passed absent-goal checks. The normal arm had zero unsupported answers and timeouts. Reverse had nine unsupported answers and 185 timeouts. Constant and erased each had three unsupported answers and two timeouts. All 18,432 episodes were replayed. The device runs shared batch hash `de1fc8e51d948ce305738325901612208bfa933fbe69ba3d18dca09b1c75dcc4`.

Run `python -m experiments.write_fit --fit DENSE --out FIT` then `python -m experiments.write_live --fit FIT --out OUT` under the GPU lease. The next architectural question is whether choice can survive removal of the hand-specified read rule.
