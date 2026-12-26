# J202-marker-subsets

Overall: **PASS** | Seeds: [223, 224, 225] | Distinct planners: term=True, avg=True

## Per-seed subset selection and evaluation

| Seed | M | Truth (subset,off) | Chosen (subset,off) | Cands | Keys | Primary | Novel | Reord | Redraw | Swp (Margin) | All-Markers (Margin, W/L) | Oracle | Pass |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 223 | 3 | (wug+zup,-1) | (wug+zup,-1) | 14 | 512/512 | 511/512 (99.8%) | 425/426 (99.8%) | 512/512 | 512/512 | 9.8% (+90.0pp) | 99.8% (+0.0pp, 0/0) | 100.0% | PASS |
| 224 | 4 | (dax+kiv,+1) | (dax+kiv,+1) | 30 | 512/512 | 511/512 (99.8%) | 428/429 (99.8%) | 512/512 | 512/512 | 9.2% (+90.6pp) | 99.8% (+0.0pp, 0/0) | 100.0% | PASS |
| 225 | 5 | (pel+wug,-1) | (pel+wug,-1) | 62 | 512/512 | 511/512 (99.8%) | 440/441 (99.8%) | 512/512 | 512/512 | 9.0% (+90.8pp) | 99.8% (+0.0pp, 0/0) | 100.0% | PASS |

## Top-5 candidates by internal validation MSE per seed

| Seed | Rank | Candidate | Val MSE | Fit Vocab |
|---:|---:|---|---:|---:|
| 223 | 1 | wug+zup:-1 | 0.00000180 | 512 |
| 223 | 2 | dax+wug+zup:-1 | 0.00000192 | 768 |
| 223 | 3 | zup:-1 | 0.01662784 | 256 |
| 223 | 4 | wug:-1 | 0.01671196 | 256 |
| 223 | 5 | dax+wug:-1 | 0.01776348 | 512 |
| 224 | 1 | dax+kiv:+1 | 0.00000178 | 512 |
| 224 | 2 | dax+kiv+zup:+1 | 0.00000191 | 768 |
| 224 | 3 | dax+kiv+wug:+1 | 0.00000192 | 768 |
| 224 | 4 | dax+kiv+wug+zup:+1 | 0.00000209 | 1024 |
| 224 | 5 | kiv:+1 | 0.01646556 | 256 |
| 225 | 1 | pel+wug:-1 | 0.00000179 | 512 |
| 225 | 2 | kiv+pel+wug:-1 | 0.00000190 | 768 |
| 225 | 3 | dax+pel+wug:-1 | 0.00000193 | 768 |
| 225 | 4 | pel+wug+zup:-1 | 0.00000193 | 768 |
| 225 | 5 | dax+kiv+pel+wug:-1 | 0.00000202 | 1024 |

## Disclosures
- Relevant cardinality remains 2 in these worlds; no arbitrary role-count or general language claim.
- Marker names per seed and shared value tokens `v000..v255` are supplied; nuisance count is not supplied.
- Internal validation holdout is the last 128 of 1024 training sequences (640 frames); refit uses all 5120 training frames.
- All-marker comparison is descriptive only (not a pass/fail gate).
- Exhaustive planning over all 16 supplied 4-step action strings.

## Replication and the all-marker control

The [independent repeat](marker-subsets-repeat.json) produced a byte-identical
score file on the same 1,536 decisions. Both encoders reached 1,533 goals
and missed the same three. The selected subsets reached 1,293 of 1,296
goals with both relevant value pairs unseen during training.

The two encoders chose different plans on three queries. Both plans reached
the goal within tolerance in each case. The all-marker control learned
from the same paired clean training states. There is no observed planning
accuracy gain from removing the irrelevant markers here. The selected
embedding tables use 512 rows per world, compared with 768, 1,024 and
1,280 rows for the controls. Searching for the subset required evaluating
14, 30 and 62 candidates respectively.
