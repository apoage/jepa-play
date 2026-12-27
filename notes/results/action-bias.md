# Can constant action scores reconcile the controller's decisions?

The [opposite-first fits](reverse-imitation.md) sometimes continue
after reaching the goal. Before changing the recurrence, check whether
one fixed offset per action could correct every decision on prescribed
paths. Compare unchanged logits, one adjustable ANSWER offset, and
all seven offsets. Offsets are allowed to differ across fits.

## Decision fixed before scoring

Each of the six frozen fits must admit offsets with a margin of at
least 0.001 across all four families jointly. Report each family
separately as well. Repeat at zero margin to distinguish ties from
a strict contradiction. A feasible result would still require a
fresh closed-loop test. An infeasible result rules out this particular
calibration for these reference decisions. Other successful paths
can exist.

Use seed 504000, 32 indices, delays one and two, both sides. Replay
the opposite-first script on 384 old revision and 512 disconnected
investigation episodes, including both offline bridge modes. Use
the exploration script for 512 connected episodes. Replay selective
retrieval for 1,344 memory episodes from seeds 505000–505015,
delays one through three, both orders and goals, all seven modes.
Reset to the fit's initial state on every history.

The scripts supply executed actions and thus determine future inputs.
The [shared step](../policy-step.md) updates its own recurrent state
at FP32 with highest matmul precision. It sees the standard feedback
observations. Reference labels are used only for scoring. Errors
count individual argmax disagreements along these histories.

## Verification method

For a target t and competing action j on one step, a bias b must satisfy

    b[t] − b[j] ≥ logit[j] − logit[t] + margin

Each constraint is a directed edge from j to t. Retain the strongest
edge for each ordered pair. If a cycle has positive total weight,
summing its inequalities gives a contradiction. Otherwise verify
the proposed offsets against every original inequality. Tied actions
can have zero-weight equality edges with no observation row.
Use exact ratios for the recorded FP32 numbers and the decimal margin.
This tests real addition to recorded scores. A rounded implementation
could behave differently near a tie.

## Results

**Four of six fits admit a constant correction on these paths.**
The all-fit gate fails. Adjusting only ANSWER fails on every joint
set. The two failures with free offsets share seed 2902. Both devices
used the same seeds and reference cases.

| Fit | Old errors | Offline errors | Connected errors | Memory errors | Joint errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 2901 | 0 | 0 | 0 | 7 | 7 |
| RTX 2902 | 6 | 23 | 0 | 8 | 37 |
| RTX 2903 | 0 | 0 | 0 | 1 | 1 |
| CMP 2901 | 0 | 0 | 0 | 4 | 4 |
| CMP 2902 | 6 | 18 | 0 | 9 | 33 |
| CMP 2903 | 0 | 1 | 0 | 4 | 5 |
| Steps per fit | 3008 | 4096 | 5376 | 12480 | 24960 |

At both margins the following counts of fits admit the specified
offsets. Each column has six fits. Family-specific offsets may differ.

| Allowed adjustment | Old | Offline | Connected | Memory | Joint |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 4 | 3 | 6 | 0 | 0 |
| ANSWER alone | 4 | 4 | 6 | 0 | 0 |
| Seven offsets | 4 | 6 | 6 | 4 | 4 |

For RTX 2902, even allowing ties, the direct revision case at index
24, delay 1, side 1, step 4 needs the offset for INSPECT_0 minus
that for INSPECT_1 to be at least 3993707/2097152. The offline
complete memory case at seed 505001, delay 3, order 0, goal 1,
step 6 requires the same difference to be at most 2137525/2097152.
Steps are zero-based. The same two rows contradict each other on
CMP, with a gap of 1441677/2097152. The old revision and memory families each have a
contradiction for 2902. This rules out a global fix even before
testing closed-loop behavior.

## Decision

Park constant corrections. The conflict includes which edge to
inspect. A stopping adjustment alone cannot solve it. Investigate
how the controller represents the selected side across these tasks.
Do not reuse offsets derived from this evaluation for training or
claim that a previously unseen path would improve.

## Reproduce

Use the matching frozen J500 fit directory on each device. The
repeat ran on the CMP with the remote wrapper and exp.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest
orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.bias_eval --fit .data/j500/reverse --out .data/j504/audit
```
