# J354–356 · Choosing when to inspect

**Failed.** All three fits missed every case at the unseen middle delay.
Across 1,536 decisions there, 314 episodes ended before the cue and the
remaining 1,222 advanced past it. No episode reached the cue and picked
the wrong side. We cannot infer that the model remembered the right side
on missed trials. This is a new fit of the [same architecture](boundary-practice.md),
with one request per episode.

## Fresh closed-loop results

Each delay has 128 seeds with four combinations of label order and goal.
A group passes only when all four succeed. Joint groups require all twelve
cases for a seed. Columns within each triple follow delays 1, 2 and 3.

| Policy | Groups /128 | Joint /128 | Cases /512 | Early exits | Advanced at echo |
| --- | --- | ---: | --- | --- | --- |
| 2501 | 119 / 0 / 89 | 0 | 500 / 0 / 384 | 0 / 128 / 128 | 12 / 384 / 0 |
| 2502 | 119 / 0 / 89 | 0 | 503 / 0 / 381 | 0 / 131 / 131 | 9 / 381 / 0 |
| 2503 | 104 / 0 / 106 | 0 | 454 / 0 / 451 | 0 / 55 / 55 | 58 / 457 / 6 |
| Reset each frame, each fit | 0 / 0 / 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 512 / 512 / 512 |
| Fixed fourth frame | 0 / 128 / 0 | 0 | 0 / 512 / 0 | 0 / 0 / 512 | 512 / 0 / 0 |
| Echo script | 128 / 128 / 128 | 128 | 512 / 512 / 512 | 0 / 0 / 0 | 0 / 0 / 0 |

Minimum top-two logit margins across executed decisions by delay were
0.02976 / 0.00498 / 0.00498, 0.02439 / 0.00588 / 0.00588 and
0.05624 / 0.03275 / 0.03275 in fit order. No invalid actions or other
echo errors occurred. All 12,288 shared-prefix comparisons agreed.
RO02 independently replayed 12,288 traces and 47,698 calls and confirmed
the group counts and failed gate. Replay checked records, without rerunning weights.

## What the simulator supplies

The first frame pairs the left label with a persistent requested label.
The two sides have complementary labels. After one to three random
distractors, the last distractor repeats exactly. Before that echo only
advancing yields a packet and continues. At the echo only inspecting the
requested side yields a packet. All other choices terminate immediately.
There is no step number, ready flag or action mask. The cell sees only
the current frame and recurrent state. It chooses the largest predicted
packet logit across seven actions. This designed utility proxy and the
echo rule make a short equality script sufficient. No planning claim follows.

## Frozen protocol

Each fit needed at least 116 groups per delay and jointly, and a gain of
at least 26 groups over its reset version at every delay. Reset and fixed
controls had to score zero jointly and the script had to be perfect.
Fresh seeds 355800–355927 were disjoint from training seeds 354000–355023.
No fit selection. Train delays 1 and 3 only. The fourth frame during
training can only be a pre-echo frame. Recognizing the relation there
requires generalizing beyond that schedule.

We sampled five actions ahead of time per training case with NumPy RNG
354 and probabilities 0.70 for advance, 0.125 per side and 0.0125 per
other action. Only executed actions contributed binary packet prediction
loss. Of 8,192 episodes and 20,275 calls, 1,982 and 982 reached the echo
at delays 1 and 3. Those included 511 and 267 inspections with 265 and
120 hits. No teacher actions. FP32, 15,727 entries including 7,104 frozen,
Adam 0.003, batch 64, 16 epochs, 2,048 updates per fit. Frozen fingerprints
were unchanged during evaluation.

Run from the root with a fresh output directory under the GPU lease.

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda
orch-res run gpu -- .venv/bin/python -m experiments.echo_fit fit .data/j354/first
orch-res run gpu -- .venv/bin/python -m experiments.echo_eval .data/j354/first .data/j354/eval
```

Next separate recognition of the repeated frame from retention of the
requested side on matched prefixes. A fixed schedule and a learned
comparison make different predictions at the same step.
