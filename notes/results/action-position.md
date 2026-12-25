# J34 Action Position: Can a Retrieved Action Belong Anywhere?

The goal is the unit-normalized true three-step rollout with Gaussian noise added before normalization. A local search tries up to two steps and then up to five. Only unresolved queries access the store.

The four calls assume the external action sits in the middle. Both the primary and fixed-middle control reuse these same calls. Their counts must not be added together. The primary tests every placement of each returned action. The twelve-call control also varies the assumed placement when requesting actions.

- **Backend:** `gpu`
- **Seeds:** `[38, 39, 40]`
- **Primary (4-call) all seeds pass:** `False`
- **Control (12-call) all seeds pass:** `True`
- **Config:** `dim=12`, `n_local_per_map=96`, `n_ext_indexed=8`, `n_ext_per_map=96`, `queries=448` (64 ext + 64 abs per position, 64 local L=3), `sigma=0.03`, `ridge=0.001`, `noise_std=0.01`, `tie_atol=1e-12`

## Seed 38 (primary=`False`, full_12=`True`, data=`True`)

- Cluster recovery: `192/192` (swap=`1`)
- Base LOO q95: `0.048856` rad; L3 cutoff: `0.084621` rad
- Physical calls: `{'primary': 1536, 'mid': 1536, 'c12': 4608}`
- Disjoint check: `{'start_hits': 0, 'goal_hits': 0, 'intermediate_hits': 0}`
- Alternative-plan check: `{'absent_local_alt_hits': 0, 'absent_ext_alt_hits': 0, 'external_local_alt_hits': 0}`

| Arm | Set | Total | Exact | Abstain/Tie | Wrong | Recall | Calls |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| primary | ext_first | 64 | 27 | 37 | 0 | 27 | 256 |
| primary | ext_middle | 64 | 64 | 0 | 0 | 64 | 256 |
| primary | ext_last | 64 | 29 | 35 | 0 | 29 | 256 |
| primary | abs_first | 64 | 0 | 64 | 0 | 0 | 256 |
| primary | abs_middle | 64 | 0 | 64 | 0 | 0 | 256 |
| primary | abs_last | 64 | 0 | 64 | 0 | 0 | 256 |
| primary | local_l3 | 64 | 64 | 0 | 0 | 0 | 0 |
| fixed_middle | ext_first | 64 | 0 | 64 | 0 | 27 | 256 |
| fixed_middle | ext_middle | 64 | 64 | 0 | 0 | 64 | 256 |
| fixed_middle | ext_last | 64 | 0 | 64 | 0 | 29 | 256 |
| fixed_middle | abs_first | 64 | 0 | 64 | 0 | 0 | 256 |
| fixed_middle | abs_middle | 64 | 0 | 64 | 0 | 0 | 256 |
| fixed_middle | abs_last | 64 | 0 | 64 | 0 | 0 | 256 |
| fixed_middle | local_l3 | 64 | 64 | 0 | 0 | 0 | 0 |
| full_12 | ext_first | 64 | 64 | 0 | 0 | 64 | 768 |
| full_12 | ext_middle | 64 | 64 | 0 | 0 | 64 | 768 |
| full_12 | ext_last | 64 | 64 | 0 | 0 | 64 | 768 |
| full_12 | abs_first | 64 | 0 | 64 | 0 | 0 | 768 |
| full_12 | abs_middle | 64 | 0 | 64 | 0 | 0 | 768 |
| full_12 | abs_last | 64 | 0 | 64 | 0 | 0 | 768 |
| full_12 | local_l3 | 64 | 64 | 0 | 0 | 0 | 0 |

## Seed 39 (primary=`False`, full_12=`True`, data=`True`)

- Cluster recovery: `192/192` (swap=`1`)
- Base LOO q95: `0.045656` rad; L3 cutoff: `0.079079` rad
- Physical calls: `{'primary': 1536, 'mid': 1536, 'c12': 4608}`
- Disjoint check: `{'start_hits': 0, 'goal_hits': 0, 'intermediate_hits': 0}`
- Alternative-plan check: `{'absent_local_alt_hits': 0, 'absent_ext_alt_hits': 0, 'external_local_alt_hits': 0}`

| Arm | Set | Total | Exact | Abstain/Tie | Wrong | Recall | Calls |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| primary | ext_first | 64 | 25 | 39 | 0 | 25 | 256 |
| primary | ext_middle | 64 | 64 | 0 | 0 | 64 | 256 |
| primary | ext_last | 64 | 28 | 36 | 0 | 28 | 256 |
| primary | abs_first | 64 | 0 | 64 | 0 | 0 | 256 |
| primary | abs_middle | 64 | 0 | 64 | 0 | 0 | 256 |
| primary | abs_last | 64 | 0 | 64 | 0 | 0 | 256 |
| primary | local_l3 | 64 | 64 | 0 | 0 | 0 | 0 |
| fixed_middle | ext_first | 64 | 0 | 64 | 0 | 25 | 256 |
| fixed_middle | ext_middle | 64 | 64 | 0 | 0 | 64 | 256 |
| fixed_middle | ext_last | 64 | 0 | 64 | 0 | 28 | 256 |
| fixed_middle | abs_first | 64 | 0 | 64 | 0 | 0 | 256 |
| fixed_middle | abs_middle | 64 | 0 | 64 | 0 | 0 | 256 |
| fixed_middle | abs_last | 64 | 0 | 64 | 0 | 0 | 256 |
| fixed_middle | local_l3 | 64 | 64 | 0 | 0 | 0 | 0 |
| full_12 | ext_first | 64 | 64 | 0 | 0 | 64 | 768 |
| full_12 | ext_middle | 64 | 64 | 0 | 0 | 64 | 768 |
| full_12 | ext_last | 64 | 64 | 0 | 0 | 64 | 768 |
| full_12 | abs_first | 64 | 0 | 64 | 0 | 0 | 768 |
| full_12 | abs_middle | 64 | 0 | 64 | 0 | 0 | 768 |
| full_12 | abs_last | 64 | 0 | 64 | 0 | 0 | 768 |
| full_12 | local_l3 | 64 | 64 | 0 | 0 | 0 | 0 |

## Seed 40 (primary=`False`, full_12=`True`, data=`True`)

- Cluster recovery: `192/192` (swap=`1`)
- Base LOO q95: `0.047269` rad; L3 cutoff: `0.081872` rad
- Physical calls: `{'primary': 1536, 'mid': 1536, 'c12': 4608}`
- Disjoint check: `{'start_hits': 0, 'goal_hits': 0, 'intermediate_hits': 0}`
- Alternative-plan check: `{'absent_local_alt_hits': 0, 'absent_ext_alt_hits': 0, 'external_local_alt_hits': 0}`

| Arm | Set | Total | Exact | Abstain/Tie | Wrong | Recall | Calls |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| primary | ext_first | 64 | 25 | 39 | 0 | 25 | 256 |
| primary | ext_middle | 64 | 64 | 0 | 0 | 64 | 256 |
| primary | ext_last | 64 | 27 | 37 | 0 | 27 | 256 |
| primary | abs_first | 64 | 0 | 64 | 0 | 0 | 256 |
| primary | abs_middle | 64 | 0 | 64 | 0 | 0 | 256 |
| primary | abs_last | 64 | 0 | 64 | 0 | 0 | 256 |
| primary | local_l3 | 64 | 64 | 0 | 0 | 0 | 0 |
| fixed_middle | ext_first | 64 | 0 | 64 | 0 | 25 | 256 |
| fixed_middle | ext_middle | 64 | 64 | 0 | 0 | 64 | 256 |
| fixed_middle | ext_last | 64 | 0 | 64 | 0 | 27 | 256 |
| fixed_middle | abs_first | 64 | 0 | 64 | 0 | 0 | 256 |
| fixed_middle | abs_middle | 64 | 0 | 64 | 0 | 0 | 256 |
| fixed_middle | abs_last | 64 | 0 | 64 | 0 | 0 | 256 |
| fixed_middle | local_l3 | 64 | 64 | 0 | 0 | 0 | 0 |
| full_12 | ext_first | 64 | 64 | 0 | 0 | 64 | 768 |
| full_12 | ext_middle | 64 | 64 | 0 | 0 | 64 | 768 |
| full_12 | ext_last | 64 | 64 | 0 | 0 | 64 | 768 |
| full_12 | abs_first | 64 | 0 | 64 | 0 | 0 | 768 |
| full_12 | abs_middle | 64 | 0 | 64 | 0 | 0 | 768 |
| full_12 | abs_last | 64 | 0 | 64 | 0 | 0 | 768 |
| full_12 | local_l3 | 64 | 64 | 0 | 0 | 0 | 0 |

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.action_position
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_action_position.py
```

## Limitations

- Tiny fixed length-3 grammar (`{r-a-b, a-r-b, a-b-r}` and local H<=5).
- 8-entry linear-scan store with opaque IDs and tie refusal.
- Known `k=2` local clusters and orthogonality prior (`W.T` inverse).
- Heuristic J32 LOO cutoff `sqrt(L) * q95_higher` with no formal coverage guarantee.
