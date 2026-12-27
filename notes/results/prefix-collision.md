# Two exact routes require different actions after identical observations

**The original switch task and the new offline investigation cannot
both receive perfect exact-route scores from one deterministic policy
with the current inputs.** At the first mismatch their complete input
and action histories agree. The switch reference requires RETURN.
The investigation reference requires INSPECT_0.

This is a property of the task pair. It explains an ambiguity in the
[offline test](disconnect.md). It does not identify why a particular
fit selected RETURN or rule out reaching a goal by a different route.

## Evidence

Before scoring, require all pairs to agree byte for byte through
the mismatch at zero-based step d+4 and have identical earlier actions.
Require opposite next labels and two valid terminal answers when each
reference is executed in its own world. For historical pairs also match
the original training observations, actions through the divergent label
and active masks. Require the budget and connected controls to separate
every pair and the offline memory flag to distinguish none.

| Paired replay | Exact collisions | Budget separates | Availability alone separates | Connecting new world separates |
| --- | ---: | ---: | ---: | ---: |
| Fresh, seed 490000 | 128/128 | 128 | 0 | 128 |
| Historical, seed 406000 | 448/448 | 448 | 0 | 448 |

Both sets use delays 1 and 2, both sides and respectively 32 and 112
indices. Each controller input has 78 FP32 entries including executed
inspection feedback. All paired references terminated correctly.
The historical switch side matched all 448 original unrotated J480
demonstrations. We constructed the other side using the same seeds
and indices. These pairs do **not** show contradictory labels stored
together in the original training batch.

The switch reference takes d+7 operations and has exactly that budget.
The branch hit takes d+6 operations with budget d+13. Neither needs
a read. At the mismatch there are three versus nine operations left,
including the current step. The [budget view](../../experiments/budget_view.py)
places that count divided by 16 in slot 77, which is zero in these
packed histories. The main comparison keeps the clock hidden. The
connected control changes only the reset availability bit in the prefix.

## Decision

A clock could identify the task directly. The [clock control](branch-clock.md)
already demonstrated such shortcuts in another setting. First test
consistent supervision under the longer deadline and report how much
old deadline performance it costs. No neural parameters were trained or
scored here. This CPU audit compares reference histories.

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 19 taskset -c 10,11 .venv/bin/python -m experiments.prefix_collision --out .data/j490/result.json
```
