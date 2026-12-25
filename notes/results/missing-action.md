# J33 Missing Action: Deeper Search, Ask, or Stop?

- **Backend:** `gpu`
- **Seeds:** `[35, 36, 37]`
- **All seeds pass:** `True`
- **Config:** `dim=12`, `n_local_per_map=96`, `n_ext_indexed=8`, `n_ext_per_map=96`, `queries_per_set=128` (512 total), `sigma=0.03`, `ridge=0.001`, `noise_std=0.01`, `tie_atol=1e-12`
- **Search grammar (hardcoded):** local H<=2 -> local H<=5 (refusals only) -> 4 template queries `(a, b) in {0,1}^2` with `desired_in = start @ W_a`, `desired_out = goal @ W_b.T` (orthogonal prior) over an **8-entry linear scan** store -> length-3 rerank and J32 cutoff `cutoffs[3]`.

## Seed 35 (pass=`True`)

- Cluster recovery: `192/192` (swap=`0`)
- Base LOO q95: `0.047935` rad; L3 cutoff: `0.083025` rad
- Physical lookup calls: `{'primary': 1024, 'disconnected': 0, 'wrong_key': 1024}`
- Local goals queried: `0/256`
- External net exact over wrong-key: `128`
- Disconnected abstain (ext+absent): `256/256`
- Total primary wrong: `0`
- Disjoint check: `{'start_hits': 0, 'goal_hits': 0, 'intermediate_hits': 0}`
- Alternative-plan check: `{'external_local_alt_hits': 0, 'absent_local_alt_hits': 0, 'absent_ext_alt_hits': 0}`

| Set | Total | Exact | Abstain/Tie | Wrong | H2 | H5 | EXT | Queried | Lookups | Disc Abstain | Wrong-Key Exact |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| local_short | 128 | 128 | 0 | 0 | 128 | 0 | 0 | 0 | 0 | 0 | 128 |
| local_long | 128 | 128 | 0 | 0 | 0 | 128 | 0 | 0 | 0 | 0 | 128 |
| external | 128 | 128 | 0 | 0 | 0 | 0 | 128 | 128 | 512 | 128 | 0 |
| absent | 128 | 0 | 128 | 0 | 0 | 0 | 0 | 128 | 512 | 128 | 0 |

## Seed 36 (pass=`True`)

- Cluster recovery: `192/192` (swap=`0`)
- Base LOO q95: `0.045466` rad; L3 cutoff: `0.078750` rad
- Physical lookup calls: `{'primary': 1028, 'disconnected': 0, 'wrong_key': 1028}`
- Local goals queried: `1/256`
- External net exact over wrong-key: `128`
- Disconnected abstain (ext+absent): `256/256`
- Total primary wrong: `0`
- Disjoint check: `{'start_hits': 0, 'goal_hits': 0, 'intermediate_hits': 0}`
- Alternative-plan check: `{'external_local_alt_hits': 0, 'absent_local_alt_hits': 0, 'absent_ext_alt_hits': 0}`

| Set | Total | Exact | Abstain/Tie | Wrong | H2 | H5 | EXT | Queried | Lookups | Disc Abstain | Wrong-Key Exact |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| local_short | 128 | 127 | 1 | 0 | 127 | 0 | 0 | 1 | 4 | 1 | 127 |
| local_long | 128 | 128 | 0 | 0 | 0 | 128 | 0 | 0 | 0 | 0 | 128 |
| external | 128 | 128 | 0 | 0 | 0 | 0 | 128 | 128 | 512 | 128 | 0 |
| absent | 128 | 0 | 128 | 0 | 0 | 0 | 0 | 128 | 512 | 128 | 0 |

## Seed 37 (pass=`True`)

- Cluster recovery: `192/192` (swap=`0`)
- Base LOO q95: `0.046824` rad; L3 cutoff: `0.081102` rad
- Physical lookup calls: `{'primary': 1024, 'disconnected': 0, 'wrong_key': 1024}`
- Local goals queried: `0/256`
- External net exact over wrong-key: `128`
- Disconnected abstain (ext+absent): `256/256`
- Total primary wrong: `0`
- Disjoint check: `{'start_hits': 0, 'goal_hits': 0, 'intermediate_hits': 0}`
- Alternative-plan check: `{'external_local_alt_hits': 0, 'absent_local_alt_hits': 0, 'absent_ext_alt_hits': 0}`

| Set | Total | Exact | Abstain/Tie | Wrong | H2 | H5 | EXT | Queried | Lookups | Disc Abstain | Wrong-Key Exact |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| local_short | 128 | 128 | 0 | 0 | 128 | 0 | 0 | 0 | 0 | 0 | 128 |
| local_long | 128 | 128 | 0 | 0 | 0 | 128 | 0 | 0 | 0 | 0 | 128 |
| external | 128 | 128 | 0 | 0 | 0 | 0 | 128 | 128 | 512 | 128 | 0 |
| absent | 128 | 0 | 128 | 0 | 0 | 0 | 0 | 128 | 512 | 128 | 0 |

## Reproduction

Goals are unit-normalized true rollouts plus Gaussian observation noise before normalization. External training uses seed + 2000 and queries use seed + 3000. The overlap check includes both local and external demonstrations. Wrong-key queries negate the requested output.

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.missing_action
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_missing_action.py
```

## Limitations

- Template-constrained model-based querying (`a-r-b` length 3), not discovery of arbitrary tool language.
- Hardcoded 8-entry linear scan store with opaque IDs.
- Known `k=2` local clusters and orthogonality prior (`W_b.T` inverse).
- Heuristic J32 LOO cutoff `sqrt(L) * q95_higher` with no formal coverage guarantee.
