# Can one decision change while another survives? (J472–474)

**All three fits passed at both delays on both machines.** Adding a
state difference measured in another world changed the intended branch
while preserving the lookup choice on 766/768 trials per machine.
Changing the lookup choice while preserving the branch worked on 765/768
trials on Terminus and 764/768 on RO02.

The learned recurrent state supports selective changes in this task.
Python specified the intervention and supplied the direction. A controller
with two explicit bits can do this too. We have no evidence here of
autonomous editing, independent neural modules or a general planning
algorithm.

## Intervention

Use the [frozen J465 fits](persistence.md) and the [J469 timing](state-carry.md).
Each model selects three inspections from its learned initial state.
Before the first neutral input, replace the receiver state with

`receiver + (destination − source)`

using 32 FP32 coordinates, highest matmul precision, no clipping or fitting.
For a receiver with branch b and availability a, measure the branch
change between donor plans (b, 1−a) and (1−b, 1−a). For availability,
use (1−b, a) and (1−b, 1−a). The donor pair shares vectors with each
other. The receiver has different vectors. No donor has the desired
combination of decisions. Python constructs these pairs using task labels.

The [runner](../../experiments/choice_edit.py) leaves the receiver world
intact. The seven unmasked actions compete under the original feedback
encoder and authored answer penalty. A successful trace inspects edge
zero 3 + delay times, takes the requested branch, inspects edge zero
and proposes READ if available or ABSTAIN otherwise. Stop at departure
from the common grammar or the gap decision. No request executes. No
teacher, training, rendering or answer quality test is involved.

## Decision fixed before scoring

Receiver seeds 472000–472015, delays 1 and 3, both preview orders and
goals, clean and offline gap. Donor seed adds 1,000, goal index flips,
and order is chosen for the required branch. Compare the additive edit
with the unchanged receiver, subtraction of the same difference and
replacement by the whole destination. Each control is scored against
the requested single change. Count failed prefixes as failures.

Per fit and delay require at least 95% natural joint accuracy, at least
95% joint accuracy for each edit, and a 20 percentage point joint gain
over each corresponding control. Also require at least 95% success in
both directions together, pairing opposite branch orders or opposite
availabilities at fixed seed, goal and other choice.

## Scores

Each joint count is out of 128 and each paired count out of 64.
Numbers separated by a slash are Terminus / RO02 where they differed.
Both machines repeated the same worlds and fit seeds. The grid reuses
vectors and donor states, so these are descriptive counts.

| Fit | Delay | Natural | Branch edit | Both directions | Availability edit | Both directions |
|---|---:|---:|---:|---:|---:|---:|
| 2901 | 1 | 128 | 128 | 64 | 127 | 63 |
| 2901 | 3 | 128 | 128 | 64 | 127 | 63 |
| 2902 | 1 | 128 | 128 | 64 | 128 | 64 |
| 2902 | 3 | 128 | 126 | 62 | 127 / 126 | 63 / 62 |
| 2903 | 1 | 128 | 128 | 64 | 128 | 64 |
| 2903 | 3 | 127 | 128 | 64 | 128 | 64 |

Every additive trial reached the gap and chose the requested branch.
All errors were lookup decisions. Each control scored zero exact single
changes. This contrast needs care. Whole replacement correctly switched
**both** decisions in all 768 cases per axis, and the unchanged policy
usually kept both. Subtraction sometimes left the required route early.
These controls test selectivity. They are weak competitors for solving
a task that explicitly requests a change.

## Cost and verification

| Arm | Receiver decisions | READ proposals |
|---|---:|---:|
| Natural | 6143 | 384 |
| Branch add | 6144 | 386 |
| Branch subtract | 5862 / 5861 | 146 / 147 |
| Branch whole | 6144 | 384 |
| Availability add | 6144 | 387 / 388 |
| Availability subtract | 5870 | 383 |
| Availability whole | 6144 | 384 |

The totals are 42,451 / 42,450 receiver decisions and 2,454 / 2,456
proposals. Each machine also used 2,304 donor decisions shared across
arms, charged once per unique donor prefix. Zero rows were scanned.
The [scorer](../../experiments/choice_edit_score.py) validates the full
grid, replays observations, checks state arithmetic and reports costs by
fit, delay and arm. CPU replay reproduced both reports. Archive checks
cannot independently regenerate model activations. On development seed
1402 an authored controller with two bits and prefix timing passed.
The random controller failed.

Use each machine's own J465 checkpoint root. Example on Terminus with
fresh output paths.

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest orch-res run gpu -- .venv/bin/python -m experiments.choice_edit --root .data/j464/treatment --out .data/j472/rows.jsonl
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.choice_edit_score --rows .data/j472/rows.jsonl --out .data/j472/score.json
```

Next test whether the same controller can revise a route and stop on
new evidence without any external state edits.
