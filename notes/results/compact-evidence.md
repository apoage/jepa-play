# Compact compiled evidence sidecar (J31)

Offline-compiled JSON sidecar replacing large raw vector exports (`pairs.npz`,
`names.npz`) during live checked J25 retrieval. Stores only anonymous predicted
state IDs and accepted `(country, adjective)` / `(country, city)` pairs for vetoes.

- **Schema version:** `1`
- **Seed:** `31` (J25 nav seed `23`, visual seed `25`)
- **Device:** `NVIDIA GeForce RTX 3090`
- **Goal rule:** shortest predicted path to requested role within 0.1, max depth 2
- **Overall pass:** `True`

## Sizes

| Artifact | Bytes | Ratio vs evidence |
| --- | ---: | ---: |
| Compiled evidence JSON | 4789 | 1.0x |
| J20 `relation-cue/pairs.npz` | 13876782 | 2897.64x |
| J18 `name-context/names.npz` | 9895822 | 2066.37x |

## Verification counts

- **J28 checked tasks:** 1320 (answer mismatches: 0, call mismatches: 0)
- **J30 swap-delete pairs:** 2970 (false fwd: 0, false inv: 0, deleted answers: 0, clean fwd/inv: 2484/2484)
- **Empty memory control:** 0/330 answers
- **Compiled entries:** 211 state IDs, 46 adj pairs, 43 cap pairs

## Gates

- `size_le_65536`: `True`
- `j28_exact_answer_parity`: `True`
- `j28_exact_call_parity`: `True`
- `visual_ids_match_all`: `True`
- `j30_zero_false_fwd`: `True`
- `j30_zero_false_inv`: `True`
- `j30_zero_deleted_answers`: `True`
- `empty_store_zero_answers`: `True`
- `passed`: `True`

## Notes & Limits

- This is **compiled evidence for a finite closed set** and includes relation membership information.
- No model weights or raw vectors are stored in the sidecar.
- At query time, `nav.Memory` must return a unique bidirectional link before membership is checked; the sidecar never supplies or replaces answers.
- No broad generalization claim outside the 55-country evaluation set.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.compact_evidence --data-root .data
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_compact_evidence.py
```
