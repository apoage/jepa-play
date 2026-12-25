# J38 Fit-Error-Aware Endpoint Calibration

R4/R5 near-absent round 3/3. Reuses unchanged J37 `experiments.repeat_goal.run_seed(seed)` once per fresh seed (`50, 51, 52`) and compares three identity-blind post-filters of the identical `obs4_raw` early proposal: primary leverage heuristic `q * sqrt((1/4 + 3*h)/(1 + h))` with `h = d/(n - d - 1)`, `d=12`, `n=96`, unchanged J37 `q` (`base_q95_veto`), and measurement-only `q/2` (`half_q95_veto`).

- **Backend:** `gpu`
- **Seeds:** `[50, 51, 52]`
- **Primary arm (`leverage_veto`) all seeds pass:** `False`
- **All arms all seeds pass:** `False`
- **Goal rule:** exact action identity across length-3 grammar (`first/middle/last` x 4 local pairs). Each arm passes independently per seed iff `positive >= 44/48`, `far_absent refused == 48/48`, `near_absent refused == 48/48`, zero accepted wrong, and all inherited data checks pass.
- **Config:** `dim=12`, `n_local_per_map=96`, `n_ext_indexed=8`, `n_ext_per_map=96`, `triplets=48` (`144` queries), `near_angle_rad=0.06`, `n_total_obs=4` (`1` + `3` extra from `seed+6000`), `sigma=0.03`, `ridge=0.001`, `noise_std=0.01`, `tie_atol=1e-12`, `max_calls=12`, `comparisons_per_call=8`

## Seed 50 (leverage_veto=`True`, base_q95_veto=`False`, half_q95_veto=`False`, data=`True`)

- Cluster recovery: `192/192` (swap=`0`)
- Leverage parameter: `h=0.144578`, `scale=0.772896`
- Thresholds (rad): `leverage_veto=0.037443`, `base_q95_veto=0.048445`, `half_q95_veto=0.024222` (L3 cutoff=`0.083908`)
- Early-arm physical calls (`obs4`, shared by all three post-filters): `925`
- J37 helper work (not used by J38 post-filters): `obs1_early=943`, `obs1_full_search=1728`, `obs4_full_search=1728`
- Disjoint check: `{'start_hits': 0, 'obs1_goal_hits': 0, 'extra_obs_goal_hits': 0, 'obs4_mean_goal_hits': 0, 'intermediate_hits': 0}`
- Alternative-plan check: `{'absent_local_alt_hits': 0, 'absent_ext_alt_hits': 0, 'external_local_alt_hits': 0}`
- Paired gains/losses versus `base_q95_veto` by class:
  - `leverage_veto`: positive 0/0, far_absent 0/0, near_absent 1/0
  - `half_q95_veto`: positive 0/24, far_absent 0/0, near_absent 1/0

| Arm | Pass | Class | Total | Exact | Refused | Wrong | False Accept (Pos) | Calls | Med | Max |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| leverage_veto | `True` | positive | 48 | 48 | 0 | 0 | 0 | 173 | 3.0 | 10 |
| leverage_veto | `True` | far_absent | 48 | 0 | 48 | 0 | 0 | 576 | 12.0 | 12 |
| leverage_veto | `True` | near_absent | 48 | 0 | 48 | 0 | 0 | 176 | 3.0 | 11 |
| base_q95_veto | `False` | positive | 48 | 48 | 0 | 0 | 0 | 173 | 3.0 | 10 |
| base_q95_veto | `False` | far_absent | 48 | 0 | 48 | 0 | 0 | 576 | 12.0 | 12 |
| base_q95_veto | `False` | near_absent | 48 | 0 | 47 | 1 | 1 | 176 | 3.0 | 11 |
| half_q95_veto | `False` | positive | 48 | 24 | 24 | 0 | 0 | 173 | 3.0 | 10 |
| half_q95_veto | `False` | far_absent | 48 | 0 | 48 | 0 | 0 | 576 | 12.0 | 12 |
| half_q95_veto | `False` | near_absent | 48 | 0 | 48 | 0 | 0 | 176 | 3.0 | 11 |

## Seed 51 (leverage_veto=`False`, base_q95_veto=`False`, half_q95_veto=`False`, data=`True`)

- Cluster recovery: `192/192` (swap=`0`)
- Leverage parameter: `h=0.144578`, `scale=0.772896`
- Thresholds (rad): `leverage_veto=0.035611`, `base_q95_veto=0.046075`, `half_q95_veto=0.023038` (L3 cutoff=`0.079805`)
- Early-arm physical calls (`obs4`, shared by all three post-filters): `994`
- J37 helper work (not used by J38 post-filters): `obs1_early=1036`, `obs1_full_search=1728`, `obs4_full_search=1728`
- Disjoint check: `{'start_hits': 0, 'obs1_goal_hits': 0, 'extra_obs_goal_hits': 0, 'obs4_mean_goal_hits': 0, 'intermediate_hits': 0}`
- Alternative-plan check: `{'absent_local_alt_hits': 0, 'absent_ext_alt_hits': 0, 'external_local_alt_hits': 0}`
- Paired gains/losses versus `base_q95_veto` by class:
  - `leverage_veto`: positive 0/5, far_absent 0/0, near_absent 2/0
  - `half_q95_veto`: positive 0/38, far_absent 0/0, near_absent 2/0

| Arm | Pass | Class | Total | Exact | Refused | Wrong | False Accept (Pos) | Calls | Med | Max |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| leverage_veto | `False` | positive | 48 | 43 | 5 | 0 | 0 | 197 | 3.0 | 12 |
| leverage_veto | `False` | far_absent | 48 | 0 | 48 | 0 | 0 | 576 | 12.0 | 12 |
| leverage_veto | `False` | near_absent | 48 | 0 | 48 | 0 | 0 | 221 | 3.0 | 12 |
| base_q95_veto | `False` | positive | 48 | 48 | 0 | 0 | 0 | 197 | 3.0 | 12 |
| base_q95_veto | `False` | far_absent | 48 | 0 | 48 | 0 | 0 | 576 | 12.0 | 12 |
| base_q95_veto | `False` | near_absent | 48 | 0 | 46 | 2 | 2 | 221 | 3.0 | 12 |
| half_q95_veto | `False` | positive | 48 | 10 | 38 | 0 | 0 | 197 | 3.0 | 12 |
| half_q95_veto | `False` | far_absent | 48 | 0 | 48 | 0 | 0 | 576 | 12.0 | 12 |
| half_q95_veto | `False` | near_absent | 48 | 0 | 48 | 0 | 0 | 221 | 3.0 | 12 |

## Seed 52 (leverage_veto=`True`, base_q95_veto=`True`, half_q95_veto=`False`, data=`True`)

- Cluster recovery: `192/192` (swap=`0`)
- Leverage parameter: `h=0.144578`, `scale=0.772896`
- Thresholds (rad): `leverage_veto=0.036679`, `base_q95_veto=0.047457`, `half_q95_veto=0.023728` (L3 cutoff=`0.082198`)
- Early-arm physical calls (`obs4`, shared by all three post-filters): `964`
- J37 helper work (not used by J38 post-filters): `obs1_early=1003`, `obs1_full_search=1728`, `obs4_full_search=1728`
- Disjoint check: `{'start_hits': 0, 'obs1_goal_hits': 0, 'extra_obs_goal_hits': 0, 'obs4_mean_goal_hits': 0, 'intermediate_hits': 0}`
- Alternative-plan check: `{'absent_local_alt_hits': 0, 'absent_ext_alt_hits': 0, 'external_local_alt_hits': 0}`
- Paired gains/losses versus `base_q95_veto` by class:
  - `leverage_veto`: positive 0/4, far_absent 0/0, near_absent 0/0
  - `half_q95_veto`: positive 0/31, far_absent 0/0, near_absent 0/0

| Arm | Pass | Class | Total | Exact | Refused | Wrong | False Accept (Pos) | Calls | Med | Max |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| leverage_veto | `True` | positive | 48 | 44 | 4 | 0 | 0 | 192 | 3.0 | 11 |
| leverage_veto | `True` | far_absent | 48 | 0 | 48 | 0 | 0 | 576 | 12.0 | 12 |
| leverage_veto | `True` | near_absent | 48 | 0 | 48 | 0 | 0 | 196 | 3.0 | 12 |
| base_q95_veto | `True` | positive | 48 | 48 | 0 | 0 | 0 | 192 | 3.0 | 11 |
| base_q95_veto | `True` | far_absent | 48 | 0 | 48 | 0 | 0 | 576 | 12.0 | 12 |
| base_q95_veto | `True` | near_absent | 48 | 0 | 48 | 0 | 0 | 196 | 3.0 | 12 |
| half_q95_veto | `False` | positive | 48 | 17 | 31 | 0 | 0 | 192 | 3.0 | 11 |
| half_q95_veto | `False` | far_absent | 48 | 0 | 48 | 0 | 0 | 576 | 12.0 | 12 |
| half_q95_veto | `False` | near_absent | 48 | 0 | 48 | 0 | 0 | 196 | 3.0 | 12 |

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.fit_error
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_fit_error.py
```

## Scope and Limitations

- **Synthetic scope & strict identity:** refusing a `0.06` rad near variant is a strict action-identity criterion, not a general safe-planning benchmark.
- **Approximate Gaussian leverage heuristic:** assumes one observation plus one fit in the reference vs. quarter observation variance plus three fits in the proposed length-3 rollout. It ignores vector normalization, repeated actions, correlations, ridge shrinkage, and partition error.
- **Measurement cost:** requires 4 independent noisy endpoint observations per query (4x measurement cost).
- **Single angle/map:** tested only at `0.06` rad on indexed map `0`.
- **Fixed grammar, orthogonality prior, linear scan:** length-3 grammar (`first/middle/last`), `W.T` inverse prior, and 8-entry linear-scan store with opaque IDs.
