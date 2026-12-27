# J351–353 · Training across a request boundary restores switching

**Both criteria passed.** With continuous state during training and
evaluation, the three fits switched correctly on 3,062 of 3,072 attempts.
They made every first choice correctly. The matched controls trained
with a restart and evaluated continuously repeated their first choice
on every attempt. They never switched when required.

The [previous failure](probe-pair.md) therefore has a training remedy
in this two-request setting at the same parameter count. The comparison
does not identify how the cell replaces old information or whether it
would keep information that remained relevant. Both requests still
arrive on a fixed schedule. The next question is whether the model can
choose when to advance and when to inspect.

## Fresh paired decisions

Each row covers 2,048 episodes per fit, including 1,024 requiring a
switch. The last four rows summarize the indicated
policies. Reset at evaluation restores the initial state immediately
before the second request.

| Training | Evaluation | Fit | First hits | Same side | Switch | Complete groups /128 | Wrong repeats |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Carry | Continuous | 2501 | 2,048 | 1,024 | 1,018 | 123 | 6 |
| Carry | Continuous | 2502 | 2,048 | 1,024 | 1,023 | 127 | 1 |
| Carry | Continuous | 2503 | 2,048 | 1,024 | 1,021 | 125 | 3 |
| Restart | Continuous | Each | 2,048 | 1,024 | 0 | 0 | 1,024 |
| Either | Reset | Each | 2,048 | 1,024 | 1,024 | 128 | 0 |
| Scripted | Equality | — | 2,048 | 1,024 | 1,024 | 128 | 0 |
| Scripted | Repeat | — | 2,048 | 1,024 | 0 | 0 | 1,024 |

Every policy reached the second decision every time, so conditional and
overall second success rates coincide. All ten continuous carry errors
repeated the first side. No action outside the two sensors was chosen.
Each policy made 4,096 calls. Each neural policy ran four recurrent
steps per call. The same 1,024 switch cases recur across fits.

Training included 4,096 first actions and 1,668 second actions. The
first actions delivered 1,668 packets and the second actions delivered
704. The reconstructed training arrays matched the stored dataset hash.
All six checkpoints retained the frozen comparison rows. The paired
starting fingerprints agreed and final fingerprints stayed fixed
through evaluation. Independent CPU replay on RO02 checked the 28,672
episodes and 57,344 calls, matching all counts and both gates. Replay
verified recorded actions without rerunning neural inference.

## What changed during training

We kept the [paired sensor task](probe-pair.md) and trained new weights.
In **carry**, the state after the first decision flows into the next
request and the second loss can affect the earlier computation. In
**restart**, the model begins each request from its learned initial
state. It shares parameters across requests, but the second loss cannot
flow through the first observations. We tested this gradient distinction
on a development pair.

Both arms use the same [interaction data](../../experiments/boundary_data.py).
We crossed 256 consecutive seed pairs starting at 351000 with all 16
order and goal combinations. Generator seed 351 samples two candidate
actions per case independently of the labels. Each sensor gets 40%
probability and each of the five other actions gets 4%. This deliberately
favors inspections. A first miss ends the episode. The second sample then
goes unused, the second observations are zero padding and the second
loss is masked out.

The [trainer](../../experiments/boundary_fit.py) minimizes binary
cross-entropy for the executed action at each valid decision marker,
averaged over valid decisions in each minibatch. It never supplies the
correct action or the result of an unexecuted action. Actions and
packet bits are absent from the model input. The first hit grants
access to the second request.

The two arms share an aligned initialization for each of seeds
2501–2503, with 15,727 FP32 entries including 7,104 frozen comparison
entries. Training uses the same episode permutations, Adam at 0.003,
batch 64, 16 epochs, 1,024 updates and initial state clipping to
[−1, 1]. The comparison changes both state continuity and the gradient
path. It cannot separate their effects.

## Evaluation and criteria

The [evaluator](../../experiments/boundary_eval.py) runs both arms
continuously on 128 new seed pairs from 351800 through 352055.
Each fit faces 2,048 episodes. The correct sensor at each stage is
order XOR goal. The harness supplies a left label and request, two
distractors and a marker telling the core when to act. The controller
selects one of seven actions by the largest predicted logit. Packet
presence is a designed proxy for usefulness. A simple equality script
solves the task. The harness controls the timing and the requests are
independent except for access.

A complete group requires both packets in all 16 cases for one seed
pair. Same-side and switch rates include first misses. Both gates
require the equality script to pass all groups and the repetition script
to pass none.

* **Absolute** requires each carry fit to pass at least 116/128 groups,
  get at least 99% of first decisions right and obtain both packets on
  at least 90% of each side condition.
* **Relative** requires each carry fit to gain at least 26 groups over
  its paired restart fit and lose at most 20 first decisions.

Resetting state during evaluation is a separate diagnostic for each
fit. No fit is selected or discarded. The same identities recur across
policies, so the fits are paired comparisons on shared cases.

## Reproduction

Use fresh output paths and the same CUDA backend for both phases.
Inspect the individual gates in the evaluation summary.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.boundary_fit fit .data/j351/first
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.boundary_eval .data/j351/first .data/j351/eval
```
