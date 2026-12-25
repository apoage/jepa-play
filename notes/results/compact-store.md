# J156-compact-store

Detaches J155 connected inference from build-time embedding and evidence files using a
deterministic, versioned plain-JSON snapshot (`j156-compact-store-v1`).

## Prerequisites

- Python environment with JAX (CPU), numpy, and repo dependencies.
- Compile: `.data/j91/navigator.npz`, `.data/checked-evidence.json`, and static name vectors.
- Isolated query: ONLY `j91/navigator.npz` and the compiled `snapshot.json`.

## CLI

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.compact_store \
  compile --data-root .data --snapshot .data/j156-snapshot.json
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.compact_store \
  query Kabul Albanian --data-root .data --snapshot .data/j156-snapshot.json --plain
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.compact_store \
  evaluate --data-root .data
```

## Results

- Result: **PASS**
- Snapshot size: **5294** bytes (limit 16384)
- Snapshot SHA-256: `9bb04dd6b39af6b896d7e1da98175d4bbe614180fc73a168c392333549b4e0c0` (deterministic: True)
- Keys: **166** (withheld: 38, vetoed dest keys: 19)
- Structural parity: raw=True, tombstones=True, presence=True, veto=True
- Full vs isolated mismatches: **0** / 330
- J148 replay mismatches: **0** / 330
- Isolated score: **130** correct, **200** abstain, **0** wrong, **0** wrong facts
- Visuals complete: **True**

## Trust limits & disclosures

- Use a trusted local snapshot. Withheld values remain in plain JSON.
- Evaluation observes Python open and io.open calls during isolated load and replay. It does not trace native file access.
- Snapshot contains raw goal entries, withheld flags, and vetoed destination keys only (no vectors, labels, per-query records, gold, teacher, atlas, or results).
- Fixed development store only (J91 seeds 23/25/31, shuffle 96); no tuning, no training, no network access.
