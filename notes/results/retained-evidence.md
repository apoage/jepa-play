# J282 · Does the fork score still distinguish opposite routes?

**Inconclusive across fits.** On matched worlds, all three [joint
controllers](joint-route.md) solved all 128 short quartets. Adding one
irrelevant observation cut that to 106, 77 and 117. The relative score
still distinguished the two orders on every eligible pair with a wrong
branch. Only fit 2502 had the required ten such failures. Keep the
minimum and test any proposed correction in a real rollout.

| Fit | Long quartets /128 | Eligible pairs /256 | Wrong pairs | Ordered among wrong | Correct pairs before → midpoint |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2501 | 106 | 235 | 7 | 7/7 | 228 → 235 |
| 2502 | 77 | 247 | 52 | 52/52 | 195 → 246 |
| 2503 | 117 | 245 | 3 | 3/3 | 242 → 245 |

Quartets count **actual** successes on all four episodes, including
the final answer. The last column diagnoses branch choices only.
The midpoint is calibrated with labels. No corrected action was executed.
It cannot recover a missed fork. Pairs excluded from that diagnostic
still count in the full task. The same test graphs appear across fits.

## Frozen protocol

Use the three fitted J280 checkpoints. Generate delay-three quartets
with seed 3101 for calibration (32) and 3102 for testing (128).
Shorten each world by bypassing just the last neutral node. Keep IDs,
goals, preview order and earlier observations unchanged. Budgets are
seven and eight operations. Script solved every case. All checked
common prefixes and matched fork inputs agreed. [Counts by fit](retained-evidence.json)
include skipped pairs, action totals and first divergences.

An eligible pair has the same goal in both preview orders. Both runs
reach the fork along the optimal prefix and choose a branch. Compare
the first branch logit minus the second. Ordering requires a strictly
larger difference when the first branch is correct. This comparison
uses a counterfactual twin unavailable during deployment.

For each fit freeze the midpoint of the two required-branch mean
differences over eligible long calibration pairs before generating test
worlds. Predict first only above threshold. Compare against zero.
Require at least ten failed eligible long pairs per fit. Favor a readout
test if at least 90% of these failures remain ordered, midpoint gives
at least 50% net recovery and short eligible pair accuracy loses at
most two percentage points in every fit. Favor recurrence work if at
most 60% remain ordered in every fit. Otherwise leave the question open.
Short eligible pairs remained perfect under both thresholds. The evidence
supports testing a small intervention, with no claim of repaired control.

```bash
JAX_PLATFORMS=cpu taskset -c 6,7 .venv/bin/python -m experiments.retained_evidence --data-dir .data/j280/first --output-dir .data/j282/first
```
