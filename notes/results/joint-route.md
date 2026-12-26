# J280 · Choosing a route from remembered previews

**Gate B remains open.** Three jointly trained controllers solved every fresh
quartet at familiar delays. Only one cleared all thresholds when the delay
grew by one step and the same weights had to retain [earlier stopping](interior-stop.md).
Keep the first runs. Investigate the direction of errors before another fit.

| Fit | Delay 1 | Delay 2 | Delay 3 | Delay 3 episodes | Earlier task | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 2501 | 32/32 | 32/32 | 26/32 | 120/128 | 26/32 | Fail |
| 2502 | 32/32 | 32/32 | 23/32 | 117/128 | 32/32 | Fail |
| 2503 | 32/32 | 32/32 | 30/32 | 125/128 | 32/32 | Pass |

A quartet crosses two destination orders with both possible goals. All four
must succeed. The earlier task requires all eight cases per graph. Before
scoring we required at least 90% of groups per column in every fit and
a 20 percentage point quartet advantage over each fixed side and resetting
state at the fork. Different fits have different test worlds. Differences
between rows cannot be attributed to initialization alone.
See [condition metrics and control gates](joint-route.json).

## Who chooses

The model sees a start landmark, two ordered destination vectors, one to
three unrelated vectors, a fork landmark and the chosen leaf. The goal
is always visible. Only a leaf answer counts, even when a preview matches.
The start landmark distinguishes this task from the older one, where the
first demonstration action is SAVE. The environment supplies reliable
previews and the convention that their order matches the branches.
The controller emits every operation with one recurrent step and argmax.
The exact budget of delay plus five leaves no retry. There is no search,
memory service or teacher at inference.

A scripted comparator with a phase and one match bit solved everything.
Either fixed side solved half the preview episodes and zero order pairs.
The original authored J261 policy and resetting each learned state to its
initial value at the fork both solved zero preview episodes. Resetting
also removes phase information. This alone cannot identify the stored
feature. The same-goal twins require different actions on identical fork
inputs. For the reset arm, packed fork hashes and choices matched on
all 573 pairs where both reached the fork, out of 576 pairs.

## Failure analysis

At delay three, 362/384 episodes succeeded. Of the 22 failures, three
first deviated before reaching the fork. All 19 remaining errors chose
the second destination when the first was required. This is consistent
with losing an earlier match or a biased action readout. The traces
alone do not distinguish them. Fit 2501 also failed 14 earlier-task
episodes. It abstained after exploring the first side instead of returning
to investigate the second, on seven complete and seven missing cases.

## Reproduction

The [J273 cell](comparison-features.md) has 15,694 FP32 entries including
7,104 frozen comparison entries. The other 8,590 learn by imitation.
Concatenate 1,536 J264 episodes (seed 1201) and 192 quartets per delay
at delays one and two (seed 2401). Shuffle for 16 epochs, Adam 0.003,
batch 64. Use each final frozen checkpoint for every condition. Preview
seed equals fit seed plus 300, earlier task plus 400. CPU evaluation
verifies the training batch and weights before generating test blocks.
A separate CPU replay on RO02 checked 9,216 scores and 66,186 operations
using saved actions. It did not reproduce training. The first run used
a leased RTX 3090. Choose fresh output paths.

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- taskset -c 4-7 .venv/bin/python -m experiments.joint_route --data-dir .data/j280/first
JAX_PLATFORMS=cpu taskset -c 6,7 .venv/bin/python -m experiments.route_eval --data-dir .data/j280/first --output-dir .data/j280/eval
```
