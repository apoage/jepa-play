# J40 Hidden-Suffix Retrieval and Forward Reranking

R5 test extending J39 from one known suffix to an unknown pair of anisotropic local actions `(a, b)` in `{0, 1}^2`.

## Config

- Seeds: `[56, 57, 58]`
- Dim: `12`, indexed external maps: `32`, demos/map: `96`
- Local demos/action: `96`, queries/seed: `128`, calls/arm/seed: `512`
- Noise std: `0.01`, ridge: `0.001`, tie atol: `1e-12`
- Goal rule: `unit(unit(start @ true_external @ W_a @ W_b) + noise)` with `W_0, W_1` drawn from `draw_paired_data(seed)` and `draw_paired_data(seed + 100)`, using `geomspace(0.25, 4.0, 12)` singular values and unnormalized local demo outputs.
- Query permutation: `np.random.default_rng(seed + 8000)` over all 128 `(e, a, b)` combinations exactly once.
- Retrieval: for each suffix `(a, b)`, top-1 physical lookup `(start, unit(goal @ B_b @ B_a))`. Primary `forward_solve`: `B = solve(W_fwd, I)`. Controls: `reverse_ridge` (diagnostic) and `forward_transpose`.
- Reranking: deduplicate opaque returned actions, cross with all 4 suffixes, rank by cosine of `start @ W_e @ W_fwd_a @ W_fwd_b` with `goal`. Null or tied distinct plans within `1e-12` count wrong.
- Pass gate per seed: `forward_solve >= 120/128` AND `>= +12` over `forward_transpose`, 512 calls/arm, 0 collisions.
- Overall verdict: **PASS** (3/3 seeds)

## Per-Seed Results

| Seed | forward_solve | reverse_ridge (diag) | forward_transpose | solve - trans (g/l) | solve cov/rerank | Calls | Collisions | Verdict |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 56 | 128/128 | 128/128 | 43/128 | +85 (+85/-0) | 0/0 | 512/512/512 | 0 | **PASS** |
| 57 | 127/128 | 127/128 | 53/128 | +74 (+75/-1) | 1/0 | 512/512/512 | 0 | **PASS** |
| 58 | 128/128 | 128/128 | 51/128 | +77 (+77/-0) | 0/0 | 512/512/512 | 0 | **PASS** |

## Aggregate

- `forward_solve`: `[128, 127, 128]` (mean `127.67`)
- `reverse_ridge`: `[128, 127, 128]` (mean `127.67`)
- `forward_transpose`: `[43, 53, 51]` (mean `49.00`)
- `solve - transpose`: `[85, 74, 77]`

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.hidden_suffix
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_hidden_suffix.py
```

## Limitations

- 32 linear scans per physical lookup (4 lookups per query, 512 per arm per seed).
- Fixed length-2 suffix grammar over two known local actions `{0, 1}`.
- Known, pre-labelled local demo groups (no action discovery).
- Unnormalized local demo outputs expose operator scale during fitting.
- Assumes invertible local operators `W_0, W_1`.
- No abstention or calibration study; null/tie outputs count as errors.
