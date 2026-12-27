# Where do unsupported answers start? (J410–412)

## Intervention

The six [joint controllers](joint-control.md) gave 90 unsupported answers
in 16,128 memory episodes. These are repeated measurements on the same
32 worlds. This diagnostic reuses those cases, seeds 408100–408131,
all three delays, both orders, both goals and seven memory modes.
There is no training or selection of fits. Each frozen 15,727-parameter
cell runs in FP32 at highest matmul precision on the original GPU backend.

We compare three executions against the archived selective script:

1. **Free** reproduces the original unassisted actions and outcomes.
2. **Before** executes the script up to the fork. The controller chooses
   the branch and every operation thereafter.
3. **Through** also executes the script's branch choice. The controller
   decides how to inspect, read, answer or abstain from there.

The fork decision is at zero-based step delay + 3. At every step the
controller updates its state from the observation and proposes an action.
Only the environment's executed action changes during assistance.
The script supplies no reads or terminal actions in either intervention.
Cases with already matching prefixes must stay unchanged. A successful
episode must satisfy the original evidence checks. An abstention is a
terminal action and can itself be correct.

## Decision fixed before replay

In each fit at least 80% of original unsupported cases must first differ
from the script at or before the fork, and at least 80% of the same original
cases must become full successes with guidance through the fork. Separately,
that intervention must leave zero unsupported answers across **all** cases
for every fit. These tests distinguish the benefit of supplying early
actions from the controller's ability to choose them. They cannot establish
that joint training caused the failures.

## Both criteria failed

Supplying the correct route through the fork converted 51 of 90 unsupported
answers into full successes. It removed 52 unsupported answers and introduced
four, leaving 42. Guiding only the steps before the fork recovered none of
the original 90. No original unsupported case first diverged before the
fork. Only plain 2902 cleared both criteria.

| Fit | Original unsupported | First difference at fork | Later | Recovered through fork | Newly unsupported | Final unsupported |
|---|---:|---:|---:|---:|---:|---:|
| Plain 2901 | 22 | 13 | 9 | 13 | 0 | 9 |
| Plain 2902 | 16 | 16 | 0 | 16 | 0 | 0 |
| Plain 2903 | 19 | 13 | 6 | 12 | 1 | 7 |
| Stable 2901 | 10 | 1 | 9 | 1 | 0 | 9 |
| Stable 2902 | 10 | 7 | 3 | 7 | 3 | 6 |
| Stable 2903 | 13 | 2 | 11 | 2 | 0 | 11 |

| Execution | Success /16,128 | Unsupported at delays 1/2/3 | Abstentions | READ calls | Rows scanned |
|---|---:|---|---:|---:|---:|
| Free | 14,963 | 10/13/67 | 9,575 | 8,840 | 70,576 |
| Before | 14,959 | 10/13/68 | 9,575 | 8,837 | 70,584 |
| Through | 15,309 | 10/11/21 | 9,504 | 8,838 | 70,592 |
| Script | 16,128 | 0/0/0 | 9,216 | 9,216 | 73,728 |

The most informative failures occurred **without retrieval**. With the
correct branch supplied, 29 unsupported answers were on offline complete
routes and ten on online complete routes. None of those 39 cases used
READ. In all 29 offline cases the controller inspected once after the
fork, then answered one step short of the goal. The other three unsupported
answers followed swapped replies. Free execution had 36 unsupported
answers on swapped replies, 50 on complete routes and one each on clean,
absent, spoof and disconnected gap cases.

The baseline reproduced the archived actions and outcomes. No matched
prefix changed its trajectory. Independent CPU replay on RO02 checked
64,512 trajectories including the script. The intervention isolates a
benefit of supplying actions. It gives no evidence that the controller can
repair its own route. Next test an internal comparison at the answer
readout against a simple global reduction in willingness to answer.

## Reproduction

Use the original [joint fits and evaluation archive](joint-control.md#reproduction)
on the training backend. The scorer emits per-fit mode and delay breakdowns
including terminal refusals, failure reasons and read costs.

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest
orch-res run gpu -- .venv/bin/python -m experiments.route_repair --root .data/j406/first --archive .data/j406/eval --out .data/j410/eval --held-out
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.route_analysis --root .data/j410/eval --out .data/j410/score.json --held-out
```
