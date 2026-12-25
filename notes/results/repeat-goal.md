# J37 Repeat-Goal Endpoint Calibration

R4/R5 near-absent round 2. Tests whether 4 independent noisy endpoint observations plus an endpoint-only post-filter veto at the training-only `base_q95` threshold can refuse a `0.06` rad near-absent action (`M0 @ R`) while preserving positives.

- **Backend:** `gpu`
- **Seeds:** `[47, 48, 49]`
- **Primary arm (`obs4_veto`) all seeds pass:** `False`
- **All arms all seeds pass:** `False`
- **Goal rule:** exact action identity across length-3 grammar (`first/middle/last` x 4 local pairs). Each arm passes independently per seed iff `positive >= 44/48`, `far_absent refused == 48/48`, `near_absent refused == 48/48`, zero accepted wrong, and all data checks pass.
- **Config:** `dim=12`, `n_local_per_map=96`, `n_ext_indexed=8`, `n_ext_per_map=96`, `triplets=48` (`144` queries), `near_angle_rad=0.06`, `n_total_obs=4` (`1` + `3` extra from `seed+6000`), `sigma=0.03`, `ridge=0.001`, `noise_std=0.01`, `tie_atol=1e-12`, `max_calls=12`, `comparisons_per_call=8`

## Seed 47 (obs4_veto=`False`, obs4_raw=`False`, obs1_veto=`False`, obs1_raw=`False`, data=`True`)

- Cluster recovery: `192/192` (swap=`1`)
- Base LOO q95 (veto cutoff): `0.048295` rad; L3 cutoff: `0.083649` rad
- Early-arm physical calls (shared with veto): obs1=`1035`, obs4=`1034`
- Disjoint check: `{'start_hits': 0, 'obs1_goal_hits': 0, 'extra_obs_goal_hits': 0, 'obs4_mean_goal_hits': 0, 'intermediate_hits': 0}`
- Alternative-plan check: `{'absent_local_alt_hits': 0, 'absent_ext_alt_hits': 0, 'external_local_alt_hits': 0}`
- The J35 helper also executes unused full-search controls. Additional calls obs1=1728, obs4=1728
- Paired gains/losses versus obs1_veto by class
  - obs4_veto positive 6/0, far_absent 0/0, near_absent 1/1
  - obs4_raw positive 6/0, far_absent 0/0, near_absent 0/47
  - obs1_raw positive 6/0, far_absent 0/0, near_absent 0/44

| Arm | Pass | Class | Total | Exact | Refused | Wrong | False Accept (Pos) | Calls | Med | Max |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| obs4_veto | `False` | positive | 48 | 48 | 0 | 0 | 0 | 229 | 4.0 | 11 |
| obs4_veto | `False` | far_absent | 48 | 0 | 48 | 0 | 0 | 576 | 12.0 | 12 |
| obs4_veto | `False` | near_absent | 48 | 0 | 47 | 1 | 1 | 229 | 4.5 | 11 |
| obs4_raw | `False` | positive | 48 | 48 | 0 | 0 | 0 | 229 | 4.0 | 11 |
| obs4_raw | `False` | far_absent | 48 | 0 | 48 | 0 | 0 | 576 | 12.0 | 12 |
| obs4_raw | `False` | near_absent | 48 | 0 | 0 | 48 | 48 | 229 | 4.5 | 11 |
| obs1_veto | `False` | positive | 48 | 42 | 6 | 0 | 0 | 219 | 4.0 | 11 |
| obs1_veto | `False` | far_absent | 48 | 0 | 48 | 0 | 0 | 576 | 12.0 | 12 |
| obs1_veto | `False` | near_absent | 48 | 0 | 47 | 1 | 1 | 240 | 4.0 | 12 |
| obs1_raw | `False` | positive | 48 | 48 | 0 | 0 | 0 | 219 | 4.0 | 11 |
| obs1_raw | `False` | far_absent | 48 | 0 | 48 | 0 | 0 | 576 | 12.0 | 12 |
| obs1_raw | `False` | near_absent | 48 | 0 | 3 | 45 | 45 | 240 | 4.0 | 12 |

## Seed 48 (obs4_veto=`False`, obs4_raw=`False`, obs1_veto=`False`, obs1_raw=`False`, data=`True`)

- Cluster recovery: `192/192` (swap=`1`)
- Base LOO q95 (veto cutoff): `0.047711` rad; L3 cutoff: `0.082638` rad
- Early-arm physical calls (shared with veto): obs1=`1061`, obs4=`1010`
- Disjoint check: `{'start_hits': 0, 'obs1_goal_hits': 0, 'extra_obs_goal_hits': 0, 'obs4_mean_goal_hits': 0, 'intermediate_hits': 0}`
- Alternative-plan check: `{'absent_local_alt_hits': 0, 'absent_ext_alt_hits': 0, 'external_local_alt_hits': 0}`
- The J35 helper also executes unused full-search controls. Additional calls obs1=1728, obs4=1728
- Paired gains/losses versus obs1_veto by class
  - obs4_veto positive 8/0, far_absent 0/0, near_absent 0/2
  - obs4_raw positive 8/0, far_absent 0/0, near_absent 0/47
  - obs1_raw positive 8/0, far_absent 0/0, near_absent 0/38

| Arm | Pass | Class | Total | Exact | Refused | Wrong | False Accept (Pos) | Calls | Med | Max |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| obs4_veto | `False` | positive | 48 | 48 | 0 | 0 | 0 | 215 | 4.0 | 12 |
| obs4_veto | `False` | far_absent | 48 | 0 | 48 | 0 | 0 | 576 | 12.0 | 12 |
| obs4_veto | `False` | near_absent | 48 | 0 | 46 | 2 | 2 | 219 | 4.0 | 12 |
| obs4_raw | `False` | positive | 48 | 48 | 0 | 0 | 0 | 215 | 4.0 | 12 |
| obs4_raw | `False` | far_absent | 48 | 0 | 48 | 0 | 0 | 576 | 12.0 | 12 |
| obs4_raw | `False` | near_absent | 48 | 0 | 1 | 47 | 47 | 219 | 4.0 | 12 |
| obs1_veto | `False` | positive | 48 | 40 | 8 | 0 | 0 | 210 | 4.0 | 12 |
| obs1_veto | `False` | far_absent | 48 | 0 | 48 | 0 | 0 | 576 | 12.0 | 12 |
| obs1_veto | `False` | near_absent | 48 | 0 | 48 | 0 | 0 | 275 | 5.0 | 12 |
| obs1_raw | `False` | positive | 48 | 48 | 0 | 0 | 0 | 210 | 4.0 | 12 |
| obs1_raw | `False` | far_absent | 48 | 0 | 48 | 0 | 0 | 576 | 12.0 | 12 |
| obs1_raw | `False` | near_absent | 48 | 0 | 10 | 38 | 38 | 275 | 5.0 | 12 |

## Seed 49 (obs4_veto=`False`, obs4_raw=`False`, obs1_veto=`False`, obs1_raw=`False`, data=`True`)

- Cluster recovery: `192/192` (swap=`1`)
- Base LOO q95 (veto cutoff): `0.048586` rad; L3 cutoff: `0.084154` rad
- Early-arm physical calls (shared with veto): obs1=`997`, obs4=`900`
- Disjoint check: `{'start_hits': 0, 'obs1_goal_hits': 0, 'extra_obs_goal_hits': 0, 'obs4_mean_goal_hits': 0, 'intermediate_hits': 0}`
- Alternative-plan check: `{'absent_local_alt_hits': 0, 'absent_ext_alt_hits': 0, 'external_local_alt_hits': 0}`
- The J35 helper also executes unused full-search controls. Additional calls obs1=1728, obs4=1728
- Paired gains/losses versus obs1_veto by class
  - obs4_veto positive 5/0, far_absent 0/0, near_absent 0/3
  - obs4_raw positive 5/0, far_absent 0/0, near_absent 0/48
  - obs1_raw positive 5/0, far_absent 0/0, near_absent 0/37

| Arm | Pass | Class | Total | Exact | Refused | Wrong | False Accept (Pos) | Calls | Med | Max |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| obs4_veto | `False` | positive | 48 | 48 | 0 | 0 | 0 | 161 | 2.5 | 12 |
| obs4_veto | `False` | far_absent | 48 | 0 | 48 | 0 | 0 | 576 | 12.0 | 12 |
| obs4_veto | `False` | near_absent | 48 | 0 | 45 | 3 | 3 | 163 | 3.0 | 12 |
| obs4_raw | `False` | positive | 48 | 48 | 0 | 0 | 0 | 161 | 2.5 | 12 |
| obs4_raw | `False` | far_absent | 48 | 0 | 48 | 0 | 0 | 576 | 12.0 | 12 |
| obs4_raw | `False` | near_absent | 48 | 0 | 0 | 48 | 48 | 163 | 3.0 | 12 |
| obs1_veto | `False` | positive | 48 | 43 | 5 | 0 | 0 | 164 | 3.0 | 12 |
| obs1_veto | `False` | far_absent | 48 | 0 | 48 | 0 | 0 | 576 | 12.0 | 12 |
| obs1_veto | `False` | near_absent | 48 | 0 | 48 | 0 | 0 | 257 | 4.0 | 12 |
| obs1_raw | `False` | positive | 48 | 48 | 0 | 0 | 0 | 164 | 3.0 | 12 |
| obs1_raw | `False` | far_absent | 48 | 0 | 48 | 0 | 0 | 576 | 12.0 | 12 |
| obs1_raw | `False` | near_absent | 48 | 0 | 11 | 37 | 37 | 257 | 4.0 | 12 |

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.repeat_goal
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_repeat_goal.py
```

## Scope and Limitations

- **Cost of extra independent evidence:** the primary arm requires 4 independent noisy endpoint observations per query (4x measurement cost).
- **Endpoint-only heuristic:** vetoing at `base_q95` (no `sqrt(length)` scaling) assumes only one noisy endpoint and ignores accumulated fit error across the length-3 rollout.
- **Synthetic strict identity:** refusing a `0.06` rad near variant is a strict action-identity criterion, not a general safe-planning benchmark.
- **Single angle/map:** tested only at `0.06` rad on indexed map `0`.
- **Fixed grammar, orthogonality prior, linear scan:** length-3 grammar (`first/middle/last`), `W.T` inverse prior, and 8-entry linear-scan store with opaque IDs.
