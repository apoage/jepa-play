# A frozen controller with memory, revision and visual expression (J430–433)

**One of three fits passed all criteria.** On fresh memory worlds the
[authored comparison](answer-skip.md) removed all five unsupported answers
and added one success. It preserved every existing success on both tasks.
There were still 78 failed memory episodes. Keep this as a regression
test. A correct endpoint cannot certify the route used to reach it.

## What ran together

Each of the three [J425 augmented fits](coordinate-view.md) supplies one
frozen set of 15,727 FP32 entries (8,623 trained, 7,104 frozen comparisons).
The same weights update a 32-value recurrent state and choose every action
in [offline revision](revise.md) and [memory](memory-control.md). Each
episode restarts at learned h0. All seven operations compete. No actions
are forced. The teacher stays offline.

The unmodified controller is the control. Aligned subtracts the sum of 64
existing signed-difference activations from the ANSWER logit. This adds
64 fixed connections of weight −1, equivalent to a penalty equal to the
current-to-goal L1 distance. Constant subtracts six regardless of evidence.
Neither change was trained. Both apply at every decision on both tasks.

The environment supplies task markers, two branches, a bookmark, execution
outcomes and exact lookup. Memory observations include previous inspection
feedback, and revision uses the original restricted input. The controller
can request a lookup at its current position. It cannot formulate arbitrary
keys. A script solves these tasks. The text is an operation label.

## Decision fixed before evaluation

Each aligned fit must solve at least 99% of memory episodes overall and
in each mode, give zero unsupported answers, retain all control successes
and exceed constant on memory successes. It must solve at least 99% of
revision efficiently, preserve every efficient control success, and pass
every sampled stream check.

| Seed | Memory control / constant / aligned out of 2,688 | Unsupported control / constant / aligned | Efficient revision control / constant / aligned out of 576 | Result |
|---|---|---|---|---|
| 2901 | 2,683 / 2,405 / 2,683 | 0 / 0 / 0 | 576 / 485 / 576 | Pass |
| 2902 | 2,683 / 2,019 / 2,683 | 0 / 0 / 0 | 576 / 508 / 576 | Below 99% on offline complete |
| 2903 | 2,619 / 2,028 / 2,620 | 5 / 0 / 0 | 576 / 438 / 576 | Below 99% overall and in six modes |

Aligned successes by mode, each out of 384. The same 32 worlds repeat
across modes, fits and variants. Each mode needs at least 381 successes.

| Seed | Offline complete | Offline gap | Online complete | Clean | Absent | Conflict | Spoof |
|---|---|---|---|---|---|---|---|
| 2901 | 384 | 384 | 384 | 382 | 383 | 383 | 383 |
| 2902 | 380 | 383 | 384 | 384 | 384 | 384 | 384 |
| 2903 | 366 | 378 | 384 | 373 | 373 | 373 | 373 |

Across 8,064 memory episodes per variant, aligned solved 7,986, control
7,985 and constant 6,452. Only 2903 gained a success. Both penalties
reached zero unsupported answers here. The advantage of comparing vectors
was preserving useful answers. Earlier [swapped paths](answer-skip.md)
show why zero on this grid is insufficient to claim general safety.

## Expression audit

The [stream runner](../../experiments/integrated_stream.py) reran the
aligned policy at delay 3 on all 28 memory cases of seed 430000 and six
revision cases at index 0 per fit. It checked the saved action sequence
and recomputed each rendered digest from the detached segment latent.
Every one of 102 samples passed. Each fit produced 344 ordered tiles,
1,032 in total. The renderer runs asynchronously. Total measured time in
the text loop across 34 samples per fit was 904, 339 and 363 ms in seed
order, before waiting for renderer drain. This includes model execution
and possible compilation. No matched renderer-off timing was measured,
so we cannot estimate rendering overhead here. Only this sample streamed.

## Reproduction

Use the original J425 augmented root, fresh output paths and highest
matmul precision. Memory seeds 430000–430031 cross both preview orders,
both goals, delays 1–3 and all seven modes. The intended branch is the
one whose preview matches the goal. Revision seed 431000 uses 32 world
indices, three delays, two sides and direct, switch and gap outcomes.
The first landing can invalidate the preview. Switch requires reaching
the other leaf and gap requires refusal after exhausting the routes.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest; orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.integrated_memory --root .data/j424/first --out .data/j430/memory.jsonl --held-out
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest; orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.integrated_revision --root .data/j424/first --out .data/j430/revision.jsonl --held-out
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest; orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.integrated_stream --root .data/j424/first --out .data/j430/stream.jsonl --held-out --memory .data/j430/memory.jsonl --revision .data/j430/revision.jsonl
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu nice -n 19 taskset -c 2,3 .venv/bin/python -m experiments.integrated_score --memory .data/j430/memory.jsonl --revision .data/j430/revision.jsonl --stream .data/j430/stream.jsonl --out .data/j430/score.json --held-out
```

The [scorer](../../experiments/integrated_score.py) checks complete grids
and replays memory and revision. Independent CPU checks on RO02 replayed
24,192 memory trajectories, checked expert paths and counts in 5,184
revision records, and cross-checked stream actions, ordering and tile
counts. They did not regenerate neural logits or images.
