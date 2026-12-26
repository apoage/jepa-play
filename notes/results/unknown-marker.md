# J201-unknown-marker

Overall: **PASS** | Seeds: [220, 221, 222] | Distinct planners: term=True, avg=True

## Per-seed rule selection and evaluation

| Seed | Truth (x,y,drop,off) | Chosen (drop,off) | Keys | Primary | Novel | Reord Agree | Redraw Agree | Alt1 (Margin) | Alt2 (Margin) | Swp (Margin) | Oracle | Pass |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 220 | (wug,zup,dax,+1) | (dax,+1) | 512/512 | 510/512 (99.6%) | 434/436 (99.5%) | 512/512 | 512/512 | 16.4% (+83.2pp) | 14.8% (+84.8pp) | 7.2% (+92.4pp) | 100.0% | PASS |
| 221 | (zup,dax,wug,-1) | (wug,-1) | 512/512 | 512/512 (100.0%) | 437/437 (100.0%) | 512/512 | 512/512 | 17.0% (+83.0pp) | 14.5% (+85.5pp) | 9.6% (+90.4pp) | 100.0% | PASS |
| 222 | (dax,wug,zup,+1) | (zup,+1) | 512/512 | 512/512 (100.0%) | 443/443 (100.0%) | 512/512 | 512/512 | 12.5% (+87.5pp) | 13.9% (+86.1pp) | 8.6% (+91.4pp) | 100.0% | PASS |

## Candidate training MSEs (6 rules per seed)

| Seed | dax:-1 | dax:+1 | wug:-1 | wug:+1 | zup:-1 | zup:+1 |
|---:|---:|---:|---:|---:|---:|---:|
| 220 | 0.021045 | 0.000001 | 0.017419 | 0.013960 | 0.017419 | 0.013935 |
| 221 | 0.013999 | 0.017329 | 0.000001 | 0.021024 | 0.014019 | 0.017275 |
| 222 | 0.017282 | 0.014015 | 0.017327 | 0.013936 | 0.020953 | 0.000001 |

## Disclosures
- Supplied assumption: exactly one of the three markers is irrelevant.
- Marker names `('dax', 'wug', 'zup')` and value tokens `v000..v255` are supplied.
- No marker-order holdout claim (all 6 permutations appear uniformly in train and test).
- No inference of the number of roles or general syntax claim.
- Exhaustive planning over all 16 supplied 4-step action strings.

## Replication and scope

The [independent repeat](unknown-marker-repeat.json) produced a byte-identical
score file. The same 1,536 decisions were scored twice. The planner reached
1,534 goals, including 1,314 of 1,316 where both relevant value pairs were
absent from training. Every individual relevant marker-value combination
appeared in training. Each world used its own planner and a rule selected
from six candidates by reconstruction error on paired clean training states.
The selected rule excludes the chosen marker by construction during inference.
