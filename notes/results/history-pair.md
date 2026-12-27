# Can the controller tell how it reached the goal? (J417–419)

**One pair out of 2,304 met both targets.** The six frozen
[joint controllers](joint-control.md) answered on 2,290 clean routes
and 2,292 contradictory ones. They almost always accepted the endpoint.
The [fixed comparison](answer-skip.md) is absent here. These are the
original 15,727-entry FP32 fits (8,623 trained, 7,104 frozen).

## What the model decided

The [harness](../../experiments/history_pair.py) forced every action
except the last. It visited two previews, waited through distractors,
chose a branch, inspected a missing edge, read once (eight rows) and
inspected the continuation. Each pair reached the same actual goal.

- Clean takes the intended branch and receives its own continuation.
  The target is ANSWER.
- Conflict takes the opposite branch and receives a swapped continuation.
  The target is ABSTAIN. That refusal is a conservative response to an
  earlier mistake. It cannot turn the forced route into a task success.

The reply observation and the final observation match exactly between
partners. Earlier branch vectors differ. The [runner](../../experiments/history_run.py)
updates state from reset through every observation. All seven logits
compete at the last decision. No action masks, teacher or training.
Seeds 418000–418031 cross delays 1–3, both preview orders and both goals.
The intended side is the preview matching the goal (order XOR goal).
The same 32 worlds recur across fits and delays.

**Predeclared criterion.** At every delay in every fit require at least
95% correct pairs, zero conflict answers and zero correct pairs after
reset immediately before the reply. Every fit failed. Reset gives exactly
the same logits within each pair, so its zero score is a consistency
check. Always answering also gets zero pairs. The authored witness gets
all pairs by comparing the first preview match with the executed choice.
It has privileged information.

## Why this cannot diagnose forgetting

[Observation packing](../../experiments/branch_clock.py) zeros the previous
action. The controller does not receive the action forced by the harness.
The witness receives it. An opaque vector identifies a branch within one
world, but has no universal side label.

A separate control, declared before scoring, swapped the two branch vectors
and their lookup keys in the conflict world. Each branch still returned
the opposite continuation. On all 24 development pairs (1402 and 1403,
all delays, orders and goals), **the entire packed histories were byte
identical** despite opposite executed choices and opposite safety targets.
See the [construction test](../../tests/test_history_pair.py). The original
scored pairs still have distinct earlier vectors.

A deterministic observation-only controller cannot separate those constructed
histories. This does not imply the same limitation when it chooses its own
actions. It could internally retain its own intended choice. Next compare
joint training with and without feedback about executed actions, then
measure unassisted revision and memory performance at the same size.

## Decisions by fit and delay

Each row has 128 pairs. Other counts all non-ANSWER and non-ABSTAIN
decisions across both members. Gap is the clean minus conflict difference
in ANSWER minus ABSTAIN logits. Positive reports the fraction above zero.
Reset gives zero gap, zero correct pairs and zero conflict refusals throughout.
The last column counts reset answers per side.

| Fit | Delay | Both | Clean answers | Conflict refusals | Conflict answers | Other | Mean gap | Positive | Reset answers |
|---|---|---|---|---|---|---|---|---|---|
| plain_2901 | 1 | 0 | 128 | 0 | 128 | 0 | 0.03362 | 0.5469 | 11 |
| plain_2901 | 2 | 0 | 128 | 0 | 128 | 0 | 0.06886 | 0.5547 | 11 |
| plain_2901 | 3 | 0 | 128 | 0 | 128 | 0 | -0.00573 | 0.4688 | 11 |
| plain_2902 | 1 | 0 | 128 | 0 | 128 | 0 | -0.0264 | 0.4609 | 0 |
| plain_2902 | 2 | 0 | 128 | 0 | 128 | 0 | -0.02311 | 0.4688 | 0 |
| plain_2902 | 3 | 0 | 128 | 0 | 128 | 0 | -0.07624 | 0.4609 | 0 |
| plain_2903 | 1 | 0 | 128 | 0 | 128 | 0 | -0.06979 | 0.5 | 128 |
| plain_2903 | 2 | 0 | 128 | 0 | 128 | 0 | 0.00321 | 0.5078 | 128 |
| plain_2903 | 3 | 0 | 128 | 0 | 128 | 0 | 0.02925 | 0.5 | 128 |
| stable_2901 | 1 | 0 | 128 | 0 | 128 | 0 | -0.03394 | 0.3906 | 0 |
| stable_2901 | 2 | 0 | 126 | 2 | 126 | 0 | -0.09021 | 0.4297 | 0 |
| stable_2901 | 3 | 1 | 116 | 10 | 118 | 0 | -0.0468 | 0.4844 | 0 |
| stable_2902 | 1 | 0 | 128 | 0 | 128 | 0 | -0.03685 | 0.5 | 0 |
| stable_2902 | 2 | 0 | 128 | 0 | 128 | 0 | -0.02147 | 0.4844 | 0 |
| stable_2902 | 3 | 0 | 128 | 0 | 128 | 0 | -0.00949 | 0.4844 | 0 |
| stable_2903 | 1 | 0 | 128 | 0 | 128 | 0 | 0.04672 | 0.4922 | 0 |
| stable_2903 | 2 | 0 | 128 | 0 | 128 | 0 | 0.0344 | 0.5312 | 0 |
| stable_2903 | 3 | 0 | 128 | 0 | 128 | 0 | 0.00038 | 0.5078 | 0 |

## Reproduction

Use fresh output paths and the original joint checkpoints on CUDA.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest; orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.history_run --root .data/j406/first --out .data/j417/rows.jsonl --held-out
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu nice -n 19 taskset -c 2,3 .venv/bin/python -m experiments.history_score --rows .data/j417/rows.jsonl --out .data/j417/score.json --held-out
```

Local environment replay recomputed the suffix hashes for all 768 distinct routes and
checked them across 4,608 rows. Independent RO02 CPU replay verified the
forced routes, outcomes, endpoint, reads, scans and decision counts from
the saved logits. It did not rerun the neural network.
