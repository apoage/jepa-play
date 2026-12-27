# When does a missing route justify stopping? · J397–399

**Frozen transfer failed.** The three stable policies still solved
191–192 of 192 familiar switch cases. They solved only 0–3 of 192 cases
with one missing route and none with both routes missing. Every stable
fit met the predeclared behavioral signature for stopping on the first
absence. None completed a group or produced an identical-input witness
at any delay.

| Policy | Switch /192 | One missing /192 | Both missing /192 | Premature stops /576 | Immediate stop after tentative miss /384 |
|---|---:|---:|---:|---:|---:|
| Evidence script | 192 | 192 | 192 | 0 | 0 |
| Fixed left, exhaustive | 192 | 192 | 192 | 0 | 0 |
| Stop at first miss | 192 | 0 | 0 | 384 | 384 |
| Stable 2901 | 191 | 3 | 0 | 381 | 378 |
| Stable 2902 | 192 | 0 | 0 | 384 | 384 |
| Stable 2903 | 192 | 0 | 0 | 384 | 384 |
| Plain 2901 | 178 | 9 | 0 | 381 | 350 |
| Plain 2902 | 161 | 8 | 7 | 360 | 332 |
| Plain 2903 | 181 | 2 | 0 | 382 | 376 |

Stable 2901 timed out once. No stable fit made an invalid move, used READ
or gave a rejected answer. The minimum advantage over the shortcut across
delays was zero for each stable fit. Even the seven successful both-missing
episodes for plain 2902 produced no immediate decision witnesses. Both
exhaustive scripts succeeded on all 576 cases. This fixture can be solved
by keeping track of two tried sides. The failure concerns transfer of that
behavior, not a demonstrated limit on model size.

All six parameter fingerprints matched round 54. An independent CPU
replay on RO02 reconstructed outcomes and checked success, premature
abstentions, witnesses and shortcut counts for all 5,184 traces.
It did not rerun inference.

## Frozen transfer protocol

Use the six [revision fits](revise.md) unchanged. On the old expert
paths the only missing route came last. A controller could succeed by
abstaining whenever an inspection failed. We changed which edges exist
while keeping the goal and all vectors in each triple fixed.

| Condition | Tentative branch | Other branch | Required evidence |
|---|---|---|---|
| Switch control | Wrong leaf | Goal | Reach goal |
| One missing | Missing | Goal | Reach goal |
| Both missing | Missing | Missing | Observe both distinct absences at the fork before abstaining |

There is no prescribed first side. A failed inspection leaves the cursor
at the fork. The model sees identical packed observations after the first
and second misses. A witness requires successful execution with the
first fork inspection immediately followed by the opposite inspection
and abstention. Repeated inspections of one side never establish exhaustion.
The scorer reconstructs cursor and inspection history from actions. It
does not trust the simulator's single hidden-edge flag. The policy never
sees the scorer's history.

The simulator supplies the two branches, landmark and bookmark mechanics.
The model sees restricted observations, chooses all seven actions and
has d+7 operations for d distractors. READ fails. An evidence-tracking
script follows the preview, a second script tries left first, and a
shortcut follows the preview but abstains at the first missing edge.

## Criteria fixed before scoring

For each stability-trained fit at each delay require at least 29 of 32
complete six-case groups, at least 90% witnesses over all both-missing
cases, and at least 20 percentage points more success than the shortcut.
Require no invalid operations, READs, rejected answers or premature
abstentions, perfect evidence script, matched inputs and action replay.
Plain fits are descriptive. A separate behavioral test asks whether the
policy tries the tentative route first and immediately abstains on its
absence in at least 90% of the 384 changed cases per stable fit. This
test cannot identify an internal algorithm.

## Reproduction

Use the J395 checkpoints on their original GPU backend and fresh output
directories. No updates. Seed 397000, 32 groups per delay (1, 2, 3),
two tentative sides and three variants. Each policy faces 576 episodes.
Within-group variants share inputs.

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest
orch-res run gpu -- .venv/bin/python -m experiments.absence_rollout --root .data/j394/first --out .data/j397/eval --held-out
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.absence_score --traces .data/j397/eval/traces.jsonl.gz --out .data/j397/score
```
