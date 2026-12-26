# J307–309 · Does predicting consequences improve the next choice?

**Reject this auxiliary for deployment.** On the unseen delay, joint training
passed 60/96 groups, detached 55/96 and direct 49/96. Joint gained 18 groups
and lost 13 against detached. The net 5.21 percentage points missed the
required 10. Its 11.46 point lead over direct cleared the second margin,
but direct collapsed on fit 2501 and beat joint on the other two fits.

| Fit | Training | Delay 1 | Delay 2 | Delay 3 | Legacy | Unsupported | Reads |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2501 | Joint | 32 | 32 | 29 | 32 | 0 | 1538 |
| 2501 | Detached | 31 | 32 | 27 | 32 | 0 | 1536 |
| 2501 | Direct | 29 | 20 | 0 | 31 | 52 | 1564 |
| 2502 | Joint | 32 | 29 | 17 | 32 | 0 | 1521 |
| 2502 | Detached | 32 | 31 | 25 | 30 | 1 | 1529 |
| 2502 | Direct | 32 | 32 | 28 | 31 | 0 | 1552 |
| 2503 | Joint | 32 | 32 | 14 | 32 | 4 | 1536 |
| 2503 | Detached | 32 | 32 | 3 | 32 | 26 | 1562 |
| 2503 | Direct | 32 | 32 | 21 | 32 | 3 | 1545 |

Delay and legacy columns count complete groups out of 32. Unsupported answers
and read attempts cover all three delays. Joint lost two familiar delay 2
groups on fit 2502. Two fits missed 29/32 at delay 3, where fit 2503 gave
four unsupported answers. All three joint fits had the lowest final epoch
outcome loss within their comparison. That training signal did not reliably
predict transfer. The results leave open whether the main issue is retaining
the route, using it, or interference from other training targets.

An independent CPU [replay](../../experiments/memory_replay.py) on RO02
checked the executed actions in all 24,192 distinct memory episodes against
the simulator rules. Outcomes, group counts, successes, reads and unsupported
answers agreed. This checks action consequences. It does not rerun inference.
We also recomputed legacy counts from saved rows and checked fingerprints
before and after rollout.

## What each controller gets

All nine fits start from the [J295 recipe](memory-control.md). For each
initialization (2501–2503) the three treatments share the same 5,760 scripted
demonstrations, epoch shuffles, starting weights and 1,536 additional histories.
For each history we execute both choices on separate copies of the world,
follow a scripted continuation and compare the observed endpoint with the goal.
Training sees the observation prefix through the fork and two binary matches.
Reversing the preview order reverses the label while preserving the fork
observation. Exactly one branch matches, so these labels also reveal the
correct action. The script pays for exploration during training.

| Treatment | What reaches the recurrent state in addition to imitation |
| --- | --- |
| Detached | Nothing. The outcome head trains on a copy with gradients stopped. |
| Direct | Seven-way action cross-entropy on the correct choice. Outcome gradients stop. |
| Joint | Binary cross-entropy predicting both outcomes through the recurrent state. |

The auxiliary head adds 66 training parameters, initialized to zero. It has
no direct gradient path into the action weights. We discard it before scoring.
Every deployed controller has 15,727 FP32 entries including 7,104 frozen
comparison entries. The controller chooses every action without a mask,
teacher, search or retry. This tests how training shapes state. It cannot
establish that a controller imagines futures at inference.

## Protocol and reproduction

Adam 0.003, 16 epochs of 90 updates, 64 demonstrations and 32 prefixes per
update. Both extra losses have coefficient 0.1 where enabled. Prefix seeds
307000–307063, delays 1 and 2, both preview orders and goals, offline complete,
online complete and clean memory. Continuous permutation stream seeded with
308000 plus the fit seed. The generator tests initially used training seeds
outside the development-only brief. We corrected them to 1402 before fitting.
No held-out cases were used for this check.

Fresh seeds 309000–309031 shared across treatments, delays and fits. A group
requires success on both orders × both goals × seven memory conditions.
Legacy seed 309100 tests 32 groups of eight stopping tasks. Pooled scores
count repeated measurements on 32 worlds. The preregistered joint gate
requires at least 29/32 per fit at every delay and on legacy, zero unsupported
answers, no familiar or legacy losses against detached, and delay 3 gains
of at least 10 percentage points over detached and 5 over direct.

Run from the checkout with the existing JAX CUDA environment and fresh output paths.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.future_fit --output .data/j308/first
orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.future_eval --data-dir .data/j308/first --output .data/j308/eval
```
