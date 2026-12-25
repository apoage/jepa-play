# J42 Offline-First Routing with Anonymous Local Maps

R3/R5 test evaluating whether the same frozen J41 anonymous local maps can solve new three-step local plans offline, abstain when missing an action, and selectively recover indexed plans with physical retrieval.

## Config

- Seeds: `[62, 63, 64]`
- Dim: `12`, indexed external maps: `32`, demos/map: `96`
- Local demos: `96` per action (`192` mixed), EM: `k=2`, `16` restarts, `30` rounds
- Queries/seed: `384` (`128` local, `128` indexed, `128` absent), paired triplets sharing `starts` and `goal_noise`, shuffled via `default_rng(seed + 11000)`
- Noise std: `0.01`, ridge: `0.001`
- Tie tolerance: `1e-12` cosine; angular veto: `<= 0.1` rad (~3x endpoint noise norm)
- Endpoint separation tolerance: Euclidean `1e-05`
- Goal rule: `unit(unit(exact three-step endpoint) + noise)` using J40/J41 `W_0, W_1`, `E_e`, and withheld `E_absent` from `build_external_system`.
- Offline mode: receives only starts, goals, and anonymous fitted maps (no store reference). Exhaustively ranks 8 local sequences `(c, a, b)` by cosine.
- Connected mode: preserves every accepted offline local pick (0 calls); only on abstentions issues J40's 4 physical top-1 lookups with `solve(W_fwd, I)` keys, deduplicates opaque actions, crosses with 4 suffixes, and reranks with the same unique-winner and `0.10` rad veto.
- Alignment: post-hoc max demo-label overlap (identity on tie); never uses query labels.
- Pass gate per seed: offline local `>= 120/128`, offline nonlocal refused `256/256`, connected indexed `>= 120/128`, connected absent refused `128/128`, 0 accepted wrong either mode, 0 offline calls, 4 calls per fallback (0 otherwise), local acceptances preserved, 0 demo/separation hits.
- Overall verdict: **PASS** (3/3 seeds)

## Per-Seed Results

| Seed | Demo Aligned | Off Local | Off Nonlocal Ref | Off Wrong | Conn Indexed | Conn Absent Ref | Conn Wrong | Off/Conn Calls | Coll/Sep | Verdict |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 62 | 192/192 | 128/128 | 256/256 | 0 | 128/128 | 128/128 | 0 | 0/1024 | 0 | **PASS** |
| 63 | 192/192 | 128/128 | 256/256 | 0 | 127/128 | 128/128 | 0 | 0/1024 | 0 | **PASS** |
| 64 | 192/192 | 128/128 | 256/256 | 0 | 127/128 | 128/128 | 0 | 0/1024 | 0 | **PASS** |

## Aggregate

- Offline local exact: `[128, 128, 128]`
- Offline nonlocal refused: `[256, 256, 256]`
- Offline accepted wrong: `[0, 0, 0]`
- Connected indexed exact: `[128, 127, 127]`
- Connected absent refused: `[128, 128, 128]`
- Connected accepted wrong: `[0, 0, 0]`
- Connected lookup calls: `[1024, 1024, 1024]`

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.offline_routing
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_offline_routing.py
```

## Costs & Limitations

- Cost: 16 restarts × 30 EM rounds (JAX x64 on 192×12) + 8-way local scoring per query + 4 physical linear-scan lookups (32 maps each) per offline abstention.
- Synthetic known `k=2` and fixed length-3 local / length-2 suffix grammar.
- Linear scan over opaque store (no approximate index).
- Unnormalized local demo outputs expose operator scale during fitting.
- Far absence only (`build_external_system` independent withheld map); no near-absence robustness claim.
