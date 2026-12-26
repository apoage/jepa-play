# J224-fresh-coordinate: Prospective Missing-Coordinate Requests

- **Structural / full checks (`>=95%` full, distinct final/avg, split, oracle):** PASS
- **Useful gate:** PASS
- **Stronger gate (also beats residual by >=1pp each):** PASS
- **Zero wrong stops (all cells):** NO
- **Distinct final / averaged fingerprints:** `True` / `True`

## Protocol
- Three new planner fits via unchanged J222 `run_seed` for seeds `[241, 242, 243]` sequentially under one local GPU lease (`16832` params, `2000` Adam steps, tail average `1801..2000`).
- Both views `['x_only', 'y_only']` separately, `512` starts each.
- Pure single-case policy receives only predicted endpoints in both projected pairs, visible goal pair, and indexed callback returning the two-float missing goal pair on request. Computes float64 squared distances locally and applies unchanged J223 `decide_single_case` (`sqrt(d2_second) - sqrt(d2_first) <= 0.04`).
- Exact read count enforced: one read per requested index, zero otherwise. Verified against J223 `evaluate_view` replay.
- Scoring: exact plan on full 64D simulator `L2 <= 0.10` (`sq_dist <= 0.01`) including equivalents.
- Useful gate: structural/full checks AND each seed/view asks `<=50%`, loses `<=2pp` vs always ask, gains `>=3pp` vs matched uniform.
- Stronger gate: useful AND gains `>=1pp` vs matched-count residual control in every seed/view.

## Per-Seed / Per-View Results

| Seed | View | Ask | Policy | Never | Always | Full 64D | Uniform | Residual | Rec/Harm vs Never | Wrong Stops | vs Uniform | vs Residual | Useful | Stronger |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|:---|
| 241 | x_only | 217/512 (42.38%) | 100.00% | 89.65% | 100.00% | 100.00% | 94.04% | 93.95% | +53/-0 | 0 | +5.96pp | +6.05pp | PASS | PASS |
| 241 | y_only | 218/512 (42.58%) | 99.61% | 89.84% | 100.00% | 100.00% | 94.17% | 92.97% | +50/-0 | 2 | +5.44pp | +6.64pp | PASS | PASS |
| 242 | x_only | 209/512 (40.82%) | 99.22% | 89.65% | 99.80% | 99.80% | 93.79% | 93.36% | +49/-0 | 3 | +5.42pp | +5.86pp | PASS | PASS |
| 242 | y_only | 232/512 (45.31%) | 99.80% | 88.28% | 99.80% | 99.80% | 93.50% | 92.19% | +60/-1 | 0 | +6.30pp | +7.62pp | PASS | PASS |
| 243 | x_only | 205/512 (40.04%) | 99.02% | 90.23% | 100.00% | 100.00% | 94.14% | 93.95% | +45/-0 | 5 | +4.88pp | +5.08pp | PASS | PASS |
| 243 | y_only | 245/512 (47.85%) | 100.00% | 86.33% | 100.00% | 100.00% | 92.87% | 91.60% | +70/-0 | 0 | +7.13pp | +8.40pp | PASS | PASS |

## Total Across Paired Views (not independent)

- Cases: `3072` across `6` paired seed/view cells.
- Ask: `1326/3072` (`43.16%`)
- Policy: `3060/3072` (`99.61%`)
- Never: `2734/3072` (`89.00%`)
- Always: `3070/3072` (`99.93%`)
- Full 64D: `3070/3072` (`99.93%`)
- Matched uniform expected: `93.75%` (policy `+5.86pp`)
- Residual matched: `2857/3072` (`93.00%`, policy `+6.61pp`)
- Loss vs always: `0.33pp` | Recoveries/harms vs never: `+327/-1` | Wrong stops vs always: `10`

## Limits
- Handwritten fixed threshold rule over supplied 16-plan search and continuous goal projections; trusted raw-pair answers.
- No claim of a learned query policy.

## Replication

The [independent retraining](fresh-coordinate-repeat.json) matched the first
report byte for byte. The two views share 1,536 starts and the repeat uses
the same seeds. The rule avoided 1,746 of 3,072 requests at a cost of ten
missed goals relative to always asking. Each reply supplied only the
missing sine and cosine pair. The planner computed its own distances.
