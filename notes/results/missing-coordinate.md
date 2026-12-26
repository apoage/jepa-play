# J223-missing-coordinate: Does partial-plan separation identify the need to ask?

- **Useful gate:** PASS
- **Stronger gate (also beats residual by >=1pp each):** PASS
- **Zero wrong stops (all cells):** NO

## Protocol
- Retrospective CPU diagnostic on J222 saved archives (`partial-goal.json` and `partial-goal-repeat.json`), evaluated separately (never pooled).
- Seeds `[238, 239, 240]`, views `['x_only', 'y_only']`, `512` starts each.
- Single-case rule: ask for the complementary goal pair iff `sqrt(d2_second) - sqrt(d2_first) <= 0.04` (fixed, 40% of `0.1`).
- Masked access via indexed callback; verified zero unrequested complementary reads.
- Scoring: original full 64D simulator squared distance `<= 0.01` including equivalents.
- Useful gate: each seed/view/archive asks `<=50%`, loses `<=2pp` vs always ask, gains `>=3pp` vs matched uniform.
- Stronger gate: useful AND gains `>=1pp` vs matched-count residual control in every cell.

## Results (per archive, seed, view)

### Archive: `primary` (`partial-goal.json`, sha256 `15010806d1a66ed7...`)
- Useful: `PASS` | Stronger: `PASS` | Zero wrong stops: `NO`

| Seed | View | Ask | Policy | Never | Always | Full 64D | Uniform | Residual | Rec/Harm vs Never | Wrong Stops | vs Uniform | vs Residual | Useful | Stronger |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|:---|
| 238 | x_only | 210/512 (41.02%) | 99.41% | 88.67% | 99.80% | 99.80% | 93.24% | 93.75% | +55/-0 | 2 | +6.18pp | +5.66pp | PASS | PASS |
| 238 | y_only | 219/512 (42.77%) | 99.80% | 90.04% | 99.80% | 99.80% | 94.22% | 93.36% | +51/-1 | 0 | +5.59pp | +6.45pp | PASS | PASS |
| 239 | x_only | 209/512 (40.82%) | 99.80% | 89.65% | 99.80% | 99.80% | 93.79% | 94.14% | +52/-0 | 0 | +6.01pp | +5.66pp | PASS | PASS |
| 239 | y_only | 211/512 (41.21%) | 99.61% | 89.26% | 99.80% | 99.80% | 93.60% | 92.97% | +53/-0 | 1 | +6.01pp | +6.64pp | PASS | PASS |
| 240 | x_only | 229/512 (44.73%) | 100.00% | 86.13% | 100.00% | 100.00% | 92.34% | 89.84% | +71/-0 | 0 | +7.66pp | +10.16pp | PASS | PASS |
| 240 | y_only | 236/512 (46.09%) | 99.61% | 90.82% | 100.00% | 100.00% | 95.05% | 95.12% | +45/-0 | 2 | +4.56pp | +4.49pp | PASS | PASS |

### Archive: `repeat` (`partial-goal-repeat.json`, sha256 `15010806d1a66ed7...`)
- Useful: `PASS` | Stronger: `PASS` | Zero wrong stops: `NO`

| Seed | View | Ask | Policy | Never | Always | Full 64D | Uniform | Residual | Rec/Harm vs Never | Wrong Stops | vs Uniform | vs Residual | Useful | Stronger |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|:---|
| 238 | x_only | 210/512 (41.02%) | 99.41% | 88.67% | 99.80% | 99.80% | 93.24% | 93.75% | +55/-0 | 2 | +6.18pp | +5.66pp | PASS | PASS |
| 238 | y_only | 219/512 (42.77%) | 99.80% | 90.04% | 99.80% | 99.80% | 94.22% | 93.36% | +51/-1 | 0 | +5.59pp | +6.45pp | PASS | PASS |
| 239 | x_only | 209/512 (40.82%) | 99.80% | 89.65% | 99.80% | 99.80% | 93.79% | 94.14% | +52/-0 | 0 | +6.01pp | +5.66pp | PASS | PASS |
| 239 | y_only | 211/512 (41.21%) | 99.61% | 89.26% | 99.80% | 99.80% | 93.60% | 92.97% | +53/-0 | 1 | +6.01pp | +6.64pp | PASS | PASS |
| 240 | x_only | 229/512 (44.73%) | 100.00% | 86.13% | 100.00% | 100.00% | 92.34% | 89.84% | +71/-0 | 0 | +7.66pp | +10.16pp | PASS | PASS |
| 240 | y_only | 236/512 (46.09%) | 99.61% | 90.82% | 100.00% | 100.00% | 95.05% | 95.12% | +45/-0 | 2 | +4.56pp | +4.49pp | PASS | PASS |

## Limits
- Handwritten fixed threshold rule over supplied 16-plan search and continuous goal projections.
- No claim of a learned query policy or generalization to new worlds.

## What the requests bought

Counting the two views of each of 1,536 starts separately, the rule asked
1,314 times in 3,072 decisions. It recovered 327 failures and introduced
one compared with never asking. It reached 3,063 goals versus 3,068 when
always asking. Five early stops missed a goal that asking would have reached.

The two archives are identical. These are paired views of the same starts.
The callback returns 16 precomputed complementary distances for a requested
row. It simulates access to a trusted coordinate. It does not measure the
cost of retrieving a raw coordinate or learning a question from scratch.
