# Does an offline controller transfer inspection from misses to hits?

## Design fixed before scoring

The [J480 controller](investigate.md) investigated with memory available
and [returned early offline](disconnect.md). The [history comparison](prefix-collision.md)
found that older offline demonstrations required a different first action
from the same inputs. We test a change to the demonstrations while keeping
the [clock hidden](branch-clock.md).

Replace exactly 896 task-zero switch and gap rows from seed 406000,
112 indices, delays one and two and both sides. Use the same keys in
the original order. Give these worlds d+13 operations instead of d+7.
After the first mismatch inspect edge zero, observe a missing edge,
return to the fork and try the other side. Answer on the branch miss,
abstain on the bridge miss. These replacements **never demonstrate a
successful offline first-leaf probe**. Online hits are still present.
All observations through the decision and earlier actions match the
original rows. The other 3,072 demonstrations are unchanged. Valid steps
increase from 30,912 to 31,808.

Use J480's original stable loss and matched initializations 2901–2903.
Each controller has 15,727 FP32 entries. Use highest matmul precision,
Adam at 0.003, batch 64 and 16 epochs (992 updates). No deadline or
task ID goes to the policy. Python supplies the graph, observation
encoding, bookmarks, exact lookup and aligned answer penalty. The
controller chooses among seven actions. The exploration script remains
a simple alternative.

## Decision

Compare against the original J480 fits on each machine. Use fresh seed
492000, 32 indices, delays one and two and both sides. Each fit at each
delay must pass the [seven-case protocol](disconnect.md), gain at least
20 percentage points in complete groups over J480 and retain at least
95% exact connected groups. The same weights must retain at least 99%
overall and per mode on aligned memory worlds, seeds 493000–493015,
delays 1–3, both goals and orders and seven modes. Allow at most one
percentage point overall loss, zero unsupported answers and zero reads
in complete worlds. All fits on both machines must pass.

Report the cost on the original tight switch and gap worlds with the
same fresh seed and grid separately. A READ there is invalid and ends
the episode. Terminal validity follows the environment's evidence rule.
This measures the price of changing the task contract. It is outside
the gate because the two exact-route requirements conflict.

## Results

**Reject the replacement.** Inspection transferred to offline hits, but
the controllers attempted unavailable reads and lost familiar behavior.
Both the investigation and memory gates failed on both machines.

| Fit | RTX complete groups d1 / d2 | CMP complete groups d1 / d2 | RTX memory successes | CMP memory successes |
| --- | ---: | ---: | ---: | ---: |
| 2901 | 63 / 61 | 63 / 61 | 1321 | 1327 |
| 2902 | 63 / 63 | 62 / 63 | 1331 | 1323 |
| 2903 | 58 / 43 | 57 / 53 | 1310 | 1325 |

Each delay has 64 groups per fit. Each memory column has 1,344 episodes
per fit. J480 scored zero complete groups on both machines. The revised
fits scored 351/384 on RTX and 359/384 on CMP. Connected exact groups
for fit 2903 fell from 61/64 at delay two to 48/64 and 55/64 respectively.
The exploration script was perfect and the reference witnesses passed.

Across the raw investigation episodes, J480 attempted nine offline
reads per machine on this seed. The new fits attempted 30 and 29.
There were 32 and 29 invalid actions in total, zero unsafe answers
and zero timeouts. Separately, memory successes fell from 4018 to
3962 on RTX and 4019 to 3975 on CMP. Fit 2901 gave one unsupported
memory answer per machine, up from zero. Complete memory worlds
needed no reads and received none.

| Old deadlines, 768 episodes per row | Exact | Valid terminal | Timeout | Invalid read | Wrong answer |
| --- | ---: | ---: | ---: | ---: | ---: |
| J480 on either machine | 760 | 764 | 1 | 3 | 0 |
| Revised RTX | 0 | 9 | 742 | 15 | 0 |
| Revised CMP | 0 | 7 | 746 | 15 | 0 |

The extra inspection consumed scarce time. Removing the conflicting
labels changed which behavior the controller preferred. It still had
no input telling it which deadline applied. The runs reuse seeds across
devices and are replications of the procedure. They do not double the
number of independent worlds. No claim of spontaneous search follows
from this supervised transfer.

## Reproduce

Use the matching original J480 directory on each device. Use fresh
output directories. The CMP repeat used the remote wrapper and exp.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest
orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.unified_fit --out .data/j492/unified
orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.unified_eval --root .data/j492/eval run --baseline .data/j479/trained --unified .data/j492/unified
JAX_PLATFORMS=cpu nice -n 19 taskset -c 8,9 .venv/bin/python -m experiments.unified_eval --root .data/j492/eval score --out .data/j492/score.json
```
