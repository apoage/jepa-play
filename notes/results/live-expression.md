# Live expression: text and asynchronous latent visuals (J25)

Same J23 anonymous navigator (`seed=23`, `width=16`, `ridge=1e-4`,
`threshold=0.1`, `depth<=2`) and J24 local associative recall (`width=256`,
`ridge=1e-4`, `threshold=0.75`) with a seeded numpy RGB tile renderer
(`visual_seed=25`, `tile_size=16`).

- **Device:** NVIDIA GeForce RTX 3090
- **Queries per pass:** 1230 (local_familiar=240, local_fresh=330, connected_clean_fresh=330, connected_rotated_checked_fresh=330)
- **Warmup per mode:** 10
- **Measured passes:** 3 (alternating arm order)
- **Distinct tile digests:** 7
- **Overall pass:** `True`

## Median timings

| Arm | Producer (s) | Queries/s | p50 (ms) | p95 (ms) | Drain (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| text_only | 0.678847 | 1811.90 | 0.4417 | 1.6308 | 0.000000 |
| with_visuals | 0.719947 | 1708.46 | 0.4764 | 1.5390 | 0.000113 |

## Per-pass raw timings

| Pass | Order | Arm | Producer (s) | Queries/s | p50 (ms) | p95 (ms) | Drain (s) |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | text_only -> with_visuals | text_only | 0.861667 | 1427.47 | 0.4417 | 2.5812 | 0.000000 |
| 0 | text_only -> with_visuals | with_visuals | 0.948393 | 1296.93 | 0.4643 | 2.7351 | 0.000142 |
| 1 | with_visuals -> text_only | with_visuals | 0.685244 | 1794.98 | 0.4829 | 1.5390 | 0.000113 |
| 1 | with_visuals -> text_only | text_only | 0.572733 | 2147.60 | 0.4483 | 0.8841 | 0.000000 |
| 2 | text_only -> with_visuals | text_only | 0.678847 | 1811.90 | 0.4396 | 1.6308 | 0.000000 |
| 2 | text_only -> with_visuals | with_visuals | 0.719947 | 1708.46 | 0.4764 | 1.3716 | 0.000107 |

## Gates

- `answers_match_j24`: `True`
- `text_identical_on_off`: `True`
- `visual_ids_match_text_ids`: `True`
- `distinct_tile_digests_ge_3`: `True`
- `producer_overhead_ok`: `True`
- `passed`: `True`

## Coverage

- Pass 1 covered 1230 responses with 1461 text segments and 1461 tiles.
- Pass 2 covered 1230 responses with 1461 text segments and 1461 tiles.
- Pass 3 covered 1230 responses with 1461 text segments and 1461 tiles.

Both arms in every pass are checked against the saved J24 answers after timing. The tiles reflect predicted anonymous states and the missing state. Different names can share a tile. The producer measurement excludes terminal and file I/O.

## Notes & Limitations

- Producer overhead gate: `with_visuals <= 1.25 * text_only + 0.050` s per full pass.
- Drain time is measured separately after the producer loop completes.
- Unbounded FIFO queue preserves non-blocking text production; use `keep_tiles=False`
  for long sessions to retain metadata digests instead of full RGB buffers.
- No absolute paths, saved benchmark JSON, or expected labels are used during live inference.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.live_expression --data-root .data
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_live_expression.py
```
