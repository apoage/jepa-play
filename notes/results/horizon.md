# J32 Horizon Recognition Beyond Membership

- **Backend:** `gpu`
- **Seeds:** `[32, 33, 34]`
- **All seeds pass:** `True`
- **Config:** `dim=12`, `n_per_map=96` (192 demos), `sigma=0.03`, `ridge=0.001`, `noise_std=0.01`, `queries_per_length=128` (640 total), `tie_atol=1e-12`, `disjoint_atol=1e-06`, `shortest_atol=1e-05`
- **Goal rule:** exact noiseless rollout under true orthogonal maps, plus iid Gaussian noise (sd=0.01 per coord), then unit-normalized.
- **Calibration:** label-free leave-one-out angular residual (ridge leverage identity, fixed partition). Cutoff for length `L` = `sqrt(L) * q95_higher(192 one-step residuals)`. Explicitly heuristic; no formal coverage guarantee.

## Seed 32 (pass=`True`)

- Cluster recovery: `192/192` (swap=`0`)
- Base LOO q95 (higher): `0.046147` rad
- Cutoffs (rad): L1=`0.046147`, L2=`0.065261`, L3=`0.079929`, L4=`0.092294`, L5=`0.103187`
- Disjoint check: `{'start_hits': 0, 'goal_hits': 0, 'intermediate_hits': 0}`
- Length-5 shortest check: `{'length5_checked': 128, 'shorter_path_hits': 0}`
- H4 lengths 1-4: exact=`503/512`, wrong=`0`
- H4 length 5: abstained=`128/128`, forced answered=`128/128`
- H5 length 5: exact=`128/128`, paired H4-refused -> H5-exact=`128/128`
- H5 lengths 1-4: exact=`503/512`

| Length | Total | H4 Exact | H4 Abstain | H4 Tie | H4 Wrong | H4 Forced Exact | H5 Exact | H5 Abstain | H5 Tie | H5 Wrong |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 119 | 9 | 0 | 0 | 128 | 119 | 9 | 0 | 0 |
| 2 | 128 | 128 | 0 | 0 | 0 | 128 | 128 | 0 | 0 | 0 |
| 3 | 128 | 128 | 0 | 0 | 0 | 128 | 128 | 0 | 0 | 0 |
| 4 | 128 | 128 | 0 | 0 | 0 | 128 | 128 | 0 | 0 | 0 |
| 5 | 128 | 0 | 128 | 0 | 0 | 0 | 128 | 0 | 0 | 0 |

## Seed 33 (pass=`True`)

- Cluster recovery: `192/192` (swap=`0`)
- Base LOO q95 (higher): `0.046784` rad
- Cutoffs (rad): L1=`0.046784`, L2=`0.066163`, L3=`0.081032`, L4=`0.093568`, L5=`0.104612`
- Disjoint check: `{'start_hits': 0, 'goal_hits': 0, 'intermediate_hits': 0}`
- Length-5 shortest check: `{'length5_checked': 128, 'shorter_path_hits': 0}`
- H4 lengths 1-4: exact=`503/512`, wrong=`0`
- H4 length 5: abstained=`128/128`, forced answered=`128/128`
- H5 length 5: exact=`128/128`, paired H4-refused -> H5-exact=`128/128`
- H5 lengths 1-4: exact=`503/512`

| Length | Total | H4 Exact | H4 Abstain | H4 Tie | H4 Wrong | H4 Forced Exact | H5 Exact | H5 Abstain | H5 Tie | H5 Wrong |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 119 | 9 | 0 | 0 | 128 | 119 | 9 | 0 | 0 |
| 2 | 128 | 128 | 0 | 0 | 0 | 128 | 128 | 0 | 0 | 0 |
| 3 | 128 | 128 | 0 | 0 | 0 | 128 | 128 | 0 | 0 | 0 |
| 4 | 128 | 128 | 0 | 0 | 0 | 128 | 128 | 0 | 0 | 0 |
| 5 | 128 | 0 | 128 | 0 | 0 | 0 | 128 | 0 | 0 | 0 |

## Seed 34 (pass=`True`)

- Cluster recovery: `192/192` (swap=`0`)
- Base LOO q95 (higher): `0.046907` rad
- Cutoffs (rad): L1=`0.046907`, L2=`0.066336`, L3=`0.081245`, L4=`0.093814`, L5=`0.104887`
- Disjoint check: `{'start_hits': 0, 'goal_hits': 0, 'intermediate_hits': 0}`
- Length-5 shortest check: `{'length5_checked': 128, 'shorter_path_hits': 0}`
- H4 lengths 1-4: exact=`500/512`, wrong=`0`
- H4 length 5: abstained=`128/128`, forced answered=`128/128`
- H5 length 5: exact=`128/128`, paired H4-refused -> H5-exact=`128/128`
- H5 lengths 1-4: exact=`500/512`

| Length | Total | H4 Exact | H4 Abstain | H4 Tie | H4 Wrong | H4 Forced Exact | H5 Exact | H5 Abstain | H5 Tie | H5 Wrong |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 116 | 12 | 0 | 0 | 128 | 116 | 12 | 0 | 0 |
| 2 | 128 | 128 | 0 | 0 | 0 | 128 | 128 | 0 | 0 | 0 |
| 3 | 128 | 128 | 0 | 0 | 0 | 128 | 128 | 0 | 0 | 0 |
| 4 | 128 | 128 | 0 | 0 | 0 | 128 | 128 | 0 | 0 | 0 |
| 5 | 128 | 0 | 128 | 0 | 0 | 0 | 128 | 0 | 0 | 0 |

## Limitations

- Known `k=2` clusters assumed by `spectral_partition` and `fit_ridge_maps`.
- Orthogonality prior built into the affinity metric and synthetic Haar dynamics.
- Tiny exhaustive search over 30 (H=4) and 62 (H=5) binary sequences.
- Synthetic noiseless-rollout-plus-Gaussian-observation dynamics; no claim of general uncertainty.
- Cutoff `sqrt(L) * q95_higher` is heuristic with no formal coverage guarantee.
- Exact plans refer to action strings, not exact matching of noisy endpoints.
