# J41 Anonymous-Suffix Retrieval (EM Mixture of Two Regressions)

R3/R5 test removing J40's local demo grouping. The two anisotropic local demo sets (96 rows each) are concatenated and shuffled into 192 unlabelled `(x, y)` transitions.

## Config

- Seeds: `[59, 60, 61]`
- Dim: `12`, indexed external maps: `32`, demos/map: `96`
- Local demos: `96` per action (`192` mixed), queries/seed: `128`, calls/arm/seed: `512`
- Noise std: `0.01`, ridge: `0.001`, tie atol: `1e-12`
- EM: `k=2`, `16` independent restarts (`default_rng(seed+10000)`), `30` rounds, min cluster size `12`
- Mix permutation: `np.random.default_rng(seed + 9000).permutation(192)`
- Query permutation: `np.random.default_rng(seed + 8000)` over all 128 `(e, a, b)` triples exactly once
- Goal rule: `unit(unit(start @ true_external @ W_a @ W_b) + noise)` using J40 `draw_paired_data(seed)` and `draw_paired_data(seed + 100)` with `geomspace(0.25, 4.0, 12)` singular values and unnormalized local demo outputs.
- Arms: `primary` (EM mixture), `labelled` (oracle demo grouping control), `random` (frozen first random init without reassignment). All use `solve(W_fwd, I)` keys, J40 physical 4-call policy, and identical forward reranking.
- Alignment: post-hoc max demo-label overlap (identity on tie); never uses query labels.
- Pass gate per seed: `primary` demo aligned `>= 183/192`, exact triples `>= 120/128`, `>= labelled - 4`, `>= random + 40`, 512 actual calls/arm, 0 collisions.
- Overall verdict: **PASS** (3/3 seeds)

## Per-Seed Results

| Seed | Demo Aligned | Primary | Labelled | Random | Prim - Lab | Prim - Rnd | Cov/Rerank | Valid Restarts | Calls | Coll | Verdict |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 59 | 192/192 | 128/128 | 128/128 | 3/128 | +0 | +125 | 0/0 | 16/16 | 512/512/512 | 0 | **PASS** |
| 60 | 192/192 | 128/128 | 128/128 | 5/128 | +0 | +123 | 0/0 | 16/16 | 512/512/512 | 0 | **PASS** |
| 61 | 192/192 | 127/128 | 127/128 | 1/128 | +0 | +126 | 1/0 | 16/16 | 512/512/512 | 0 | **PASS** |

## Aggregate

- `primary` demo aligned: `[192, 192, 192]`
- `primary` exact triples: `[128, 128, 127]` (mean `127.67`)
- `labelled` exact triples: `[128, 128, 127]` (mean `127.67`)
- `random` exact triples: `[3, 5, 1]` (mean `3.00`)
- `primary - labelled`: `[0, 0, 0]`
- `primary - random`: `[125, 123, 126]`

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.anonymous_suffix
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_anonymous_suffix.py
```

## Costs & Limitations

- Cost: 16 restarts × 30 EM rounds (batched JAX x64 on 192×12) + 3 × 512 physical linear-scan lookups (32 maps each).
- Synthetic known `k=2` and fixed length-2 suffix grammar.
- Linear scan over opaque store (no approximate index).
- Unnormalized local demo outputs expose operator scale during fitting.
- No open-set claim (fixed 2 local operators, invertible maps).
