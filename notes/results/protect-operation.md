# J334–335 · Preserving the plan update shifts failures toward timing

**Park this freeze. Both benefit and reliability failed.** The protected
arm completed 36 more groups than plastic, short of the required 58.
It gave fewer unsupported answers but made more read-count errors and
completed 22 fewer individual episodes. The models are experimental.

## Fresh live decisions

Each row aggregates 13,824 episodes across three fits. Exact groups
require all 24 cases. Read errors sum absolute deviations from the
required number of reads. A correct count alone cannot show whether
the controller read at the right moment.

| Arm | Exact groups of 576 | Successful episodes | Unsupported answers | Read errors | Abstentions | Successful abstentions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plastic | 426 | 13,363 | 260 | 137 | 4,724 | 4,534 |
| Protected | 462 | 13,341 | 148 | 304 | 4,796 | 4,472 |
| Unrelated | 263 | 12,833 | 487 | 278 | 4,752 | 4,430 |

The protected arm had 324 unsuccessful abstentions versus 190 for
plastic. The opposite movements in group and episode scores are possible
because a group loses all credit at the first error. Fewer errors spread
across more groups can still give a lower group score.

| Fit | Plastic groups | Protected groups | Unrelated groups | Protected minus plastic | Protected unsupported |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2501 | 149 | 142 | 113 | −7 | 24 |
| 2502 | 175 | 181 | 85 | +6 | 2 |
| 2503 | 102 | 139 | 65 | +37 | 122 |

Each fit has 192 groups. Protected gained 61 and lost 25 versus plastic.
It gained 219 and lost 20 versus unrelated. The reference script passed
all 192 groups and keeping the initial choice passed none. Each script
is repeated across arms.

## Where the first wrong action occurred

Among unsupported answers, the first departure from the demonstration
occurred at the fork 126 times for plastic and 18 for protected. During
the neutral delay after the query the counts were 92 and 96. These are
separate sets of failures. The counts do not identify a causal path
between them.

| Protected fit | 1,1 | 1,2 | 2,1 | 2,2 | 1,3 | 3,1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2501 | 27 | 29 | 28 | 28 | 28 | 2 |
| 2502 | 32 | 31 | 30 | 29 | 30 | 29 |
| 2503 | 31 | 29 | 27 | 24 | 19 | 9 |

Columns give exact groups of 32 by steps of delay before and after the
query. Fit 2502 cleared the group floor everywhere but still answered
twice without support. Next test live read selection when evidence can
arrive at a second opportunity, including cases where it should be
skipped. A correct choice after an externally supplied reply cannot
establish that skill.

## What changed during training

[J333](plan-swap.md) showed that three controllers trained from a
partially written initialization used its plan coordinate differently.
Here the [training runner](../../experiments/protect_operation.py) changes
which weights can move. Every arm starts from the same J330 transfer
weights within each fit seed, including the same action heads. The
15,727-entry FP32 cell and unmasked seven-way decision remain unchanged.
All arms keep 7,104 signed comparison entries fixed.

| Arm | Additional fixed rows | Trainable entries |
| --- | --- | ---: |
| Plastic | None | 8,623 |
| Protected | Hidden 66, 67, 69, 71, 72, 77 and state 1–3 | 7,420 |
| Unrelated | Hidden 78–83 and state 16–18 | 7,420 |

The two extra masks each freeze 1,203 entries including zeros. Hidden
rows cover the input weights and bias. State rows cover the candidate,
update gate, their biases and initial state. The unrelated mask matches
the number and types of parameters. It cannot match their functional
importance. The protected arm receives the authored detector and update
throughout training. Its action heads still have to learn when to read,
choose a branch, answer or abstain. A preserved operation can be ignored.

## Frozen protocol

Training uses J331 demonstrations from seeds 313000–313031. Each arm
repeats fits 2501–2503 with matched order, 16 epochs, 3,072 examples,
batch 64, Adam at 0.003 and 768 updates. The loss is masked action
cross-entropy. Initial state is projected to [−1, 1] after each step.
Reject any initial policy solving a complete group before training.
Check frozen rows byte-for-byte at the end and at checkpoint load.

The [scorer](../../experiments/protection_score.py) pairs fresh seeds
334100–334131 across fits and arms. Delay pairs are (1,1), (1,2), (2,1),
(2,2), (1,3) and (3,1). Each group requires success and exact reference
actions for both preview orders, both goals and all six memory modes.
The winning side is order XOR goal XOR flip. Missing or unavailable
required evidence calls for abstention. The simulator supplies markers,
cursor, goal vectors and exact lookup. The controller selects every action.
The script must pass all groups and keeping the initial choice must pass
none. The same seeds recur across comparisons.

**Benefit** requires at least 58 more complete groups out of 576 than
each control, no net group loss in any fit against plastic and strictly
fewer unsupported answers than plastic. **Reliability** separately
requires at least 29/32 groups in each fit at every delay, zero unsupported
answers and zero read-count errors. These criteria were set before training.

## Reproduction

Use an unused output path and the same CUDA backend for both phases.
Check the JSON gate fields after scoring.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.protect_operation fit .data/j334/first
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.protect_operation evaluate .data/j334/first
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.protection_score .data/j334/first >.data/j334/score.json
```

## Replication limits

None of the nine initial policies passed a complete group. All arms
matched the J331 transfer training batch and initial fingerprints within
seed. Even the re-trained plastic arm had different final fingerprints
from J331. Maximum absolute differences between corresponding entries
were 0.5165, 0.7917 and 1.1529 for seeds 2501, 2502 and 2503. The
first epoch losses already differed. This does not isolate a cause.
The comparison uses the three arms trained here, with new evaluation
identities. Seeds repeat across conditions. Three fits cannot separate
all run-to-run variation from an intervention effect.

The scorer replayed distinct recorded action histories in the simulator
and rejected inconsistent outcomes. A separate RO02 CPU check reconstructed
the expected actions from task factors across 82,944 trace records including
controls. It agreed on group counts, paired differences, unsupported totals,
read errors, successes and abstentions. Neither check repeated training.
