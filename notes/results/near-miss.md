# J36 Near-Miss Absent Action

Tests the frozen J35 acceptance decision (`run_stop_early_arms`) on a never-indexed near variant `M0 @ R` (`angle=0.06` rad, six identical 2x2 rotations) alongside matched positive (`M0`) and far absent (independent 9th Haar map) queries.

- **Backend:** `gpu`
- **Seeds:** `[44, 45, 46]`
- **All seeds/arms pass:** `False`
- **Goal rule:** exact action identity across length-3 grammar (`first/middle/last` x 4 local pairs), not endpoint approximation. Pass per arm per seed iff `positive >= 44/48`, `far_absent refused == 48/48`, `near_absent refused == 48/48`, zero accepted wrong, and data checks pass.
- **Config:** `dim=12`, `n_local_per_map=96`, `n_ext_indexed=8`, `n_ext_per_map=96`, `triplets=48` (`144` queries), `near_angle_rad=0.06`, `sigma=0.03`, `ridge=0.001`, `noise_std=0.01`, `tie_atol=1e-12`, `max_calls=12`, `comparisons_per_call=8`

## Seed 44 (primary_pass=`False`, control_pass=`False`, data=`True`)

- Cluster recovery: `192/192` (swap=`0`)
- Base LOO q95: `0.049202` rad; L3 cutoff: `0.085221` rad
- Physical lookup calls: primary=`978`, control=`1728`
- Disjoint check: `{'start_hits': 0, 'goal_hits': 0, 'intermediate_hits': 0}`
- Alternative-plan check: `{'absent_local_alt_hits': 0, 'absent_ext_alt_hits': 0, 'external_local_alt_hits': 0}`
- Paired wrong-plan breakdown: `shared_same_wrong=46`, `only_early_wrong=0`, `only_control_wrong=0`, `both_diff_wrong=0`
- Matched triplets (positive/far/near) `{'primary': {'exact/refused/wrong': 46, 'exact/refused/refused': 2}, 'control': {'exact/refused/wrong': 46, 'exact/refused/refused': 2}}`
- Paired outcomes: `{'both_refused': 50, 'both_same_accept': 94, 'both_diff_accept': 0, 'early_accept_control_refuse': 0, 'early_refuse_control_accept': 0}`

| Arm | Class | Total | Exact | Refused | Wrong | Mistaken for Positive | Calls | Med | Max |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| primary | positive | 48 | 48 | 0 | 0 | 0 | 195 | 3.0 | 11 |
| primary | far_absent | 48 | 0 | 48 | 0 | 0 | 576 | 12.0 | 12 |
| primary | near_absent | 48 | 0 | 2 | 46 | 46 | 207 | 3.5 | 12 |
| control | positive | 48 | 48 | 0 | 0 | 0 | 576 | 12.0 | 12 |
| control | far_absent | 48 | 0 | 48 | 0 | 0 | 576 | 12.0 | 12 |
| control | near_absent | 48 | 0 | 2 | 46 | 46 | 576 | 12.0 | 12 |

## Seed 45 (primary_pass=`False`, control_pass=`False`, data=`True`)

- Cluster recovery: `192/192` (swap=`0`)
- Base LOO q95: `0.049000` rad; L3 cutoff: `0.084870` rad
- Physical lookup calls: primary=`988`, control=`1728`
- Disjoint check: `{'start_hits': 0, 'goal_hits': 0, 'intermediate_hits': 0}`
- Alternative-plan check: `{'absent_local_alt_hits': 0, 'absent_ext_alt_hits': 0, 'external_local_alt_hits': 0}`
- Paired wrong-plan breakdown: `shared_same_wrong=46`, `only_early_wrong=0`, `only_control_wrong=0`, `both_diff_wrong=0`
- Matched triplets (positive/far/near) `{'primary': {'exact/refused/wrong': 46, 'exact/refused/refused': 2}, 'control': {'exact/refused/wrong': 46, 'exact/refused/refused': 2}}`
- Paired outcomes: `{'both_refused': 50, 'both_same_accept': 94, 'both_diff_accept': 0, 'early_accept_control_refuse': 0, 'early_refuse_control_accept': 0}`

| Arm | Class | Total | Exact | Refused | Wrong | Mistaken for Positive | Calls | Med | Max |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| primary | positive | 48 | 48 | 0 | 0 | 0 | 207 | 3.0 | 11 |
| primary | far_absent | 48 | 0 | 48 | 0 | 0 | 576 | 12.0 | 12 |
| primary | near_absent | 48 | 0 | 2 | 46 | 46 | 205 | 3.0 | 12 |
| control | positive | 48 | 48 | 0 | 0 | 0 | 576 | 12.0 | 12 |
| control | far_absent | 48 | 0 | 48 | 0 | 0 | 576 | 12.0 | 12 |
| control | near_absent | 48 | 0 | 2 | 46 | 46 | 576 | 12.0 | 12 |

## Seed 46 (primary_pass=`False`, control_pass=`False`, data=`True`)

- Cluster recovery: `192/192` (swap=`1`)
- Base LOO q95: `0.048356` rad; L3 cutoff: `0.083755` rad
- Physical lookup calls: primary=`979`, control=`1728`
- Disjoint check: `{'start_hits': 0, 'goal_hits': 0, 'intermediate_hits': 0}`
- Alternative-plan check: `{'absent_local_alt_hits': 0, 'absent_ext_alt_hits': 0, 'external_local_alt_hits': 0}`
- Paired wrong-plan breakdown: `shared_same_wrong=43`, `only_early_wrong=0`, `only_control_wrong=0`, `both_diff_wrong=0`
- Matched triplets (positive/far/near) `{'primary': {'exact/refused/wrong': 43, 'exact/refused/refused': 5}, 'control': {'exact/refused/wrong': 43, 'exact/refused/refused': 5}}`
- Paired outcomes: `{'both_refused': 53, 'both_same_accept': 91, 'both_diff_accept': 0, 'early_accept_control_refuse': 0, 'early_refuse_control_accept': 0}`

| Arm | Class | Total | Exact | Refused | Wrong | Mistaken for Positive | Calls | Med | Max |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| primary | positive | 48 | 48 | 0 | 0 | 0 | 190 | 3.0 | 12 |
| primary | far_absent | 48 | 0 | 48 | 0 | 0 | 576 | 12.0 | 12 |
| primary | near_absent | 48 | 0 | 5 | 43 | 43 | 213 | 3.5 | 12 |
| control | positive | 48 | 48 | 0 | 0 | 0 | 576 | 12.0 | 12 |
| control | far_absent | 48 | 0 | 48 | 0 | 0 | 576 | 12.0 | 12 |
| control | near_absent | 48 | 0 | 5 | 43 | 43 | 576 | 12.0 | 12 |

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.near_miss
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_near_miss.py
```

## Scope and Limitations

- **Synthetic identity check, not general safe planning:** close goals may be reasonable approximate plans in practice; refusing a `0.06` rad near variant is a strict identity criterion under the frozen J35 cutoff.
- **Orthogonality prior:** lookup keys use `W.T` as inverse for local actions.
- **Tiny fixed grammar & linear scan:** fixed length-3 grammar (`{r-a-b, a-r-b, a-b-r}`) with an 8-entry linear-scan store and opaque IDs.
