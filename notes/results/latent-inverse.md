# Latent-inverse guard: selecting verification reads from learned maps (J84)

J25 system fitted once (`nav_seed=23`, `visual_seed=25`, `depth=2`),
teacher off, external store off, no data root.
Exact same 1200 cases as J83 with `(i + 2) % 40` destination substitution
and `(i + 1) % 40` exemplar, using J81 partial state estimation for both source and exemplar.

- **Device:** NVIDIA GeForce RTX 3090
- **Tolerance:** `0.1` (Euclidean)
- **Paired outcome matches vs J83:** 1200 / 1200 (mismatches: 0)
- **Raw read calls (incl. probes):** 17280 (J83: 28840, ratio: 0.5992, saved: 11560)
- **Guard calls:** 10960 (reciprocal accepts: 3440, witness accepts: 640, rejections: 6880, no-inverse abstains: 0)
- **Overall pass:** `True`

## Latent inverse choices

| Opaque action | Chosen inverse | src | dst | fwd dist | rev dist | Reason |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 1 | 0 | 1 | 0.000260 | 0.000374 | unique |
| 1 | 0 | 1 | 0 | 0.000374 | 0.000260 | unique |
| 2 | 3 | 1 | 2 | 0.000365 | 0.000169 | unique |
| 3 | 2 | 2 | 1 | 0.000169 | 0.000365 | unique |

## Summary by category

| Category | Correct | Abstain | Silent wrong | Total | Incorrect facts |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 240 | 0 | 0 | 240 | 0 |
| affected | 0 | 320 | 0 | 320 | 0 |
| inverse | 320 | 0 | 0 | 320 | 0 |
| independent | 320 | 0 | 0 | 320 | 0 |

## Visual stream

- Segments emitted: 1520
- Visuals rendered: 1520
- Distinct tile digests: 7
- Unique ordered IDs match: `True`

## Gates

- `clean_240_exact`: `True`
- `affected_320_abstain`: `True`
- `independent_320_correct`: `True`
- `inverse_320_correct`: `True`
- `total_880_correct`: `True`
- `reproduces_all_j83_outcomes`: `True`
- `no_wrong_final`: `True`
- `no_incorrect_emitted_fact`: `True`
- `raw_reads_le_70pct_j83`: `True`
- `visual_coverage_complete`: `True`
- `passed`: `True`

## Method and limitations

- **Explicit structural heuristic:** Before any queries, for each opaque action `a`, select a unique reverse action `b != a` using only frozen navigator `codes`, `maps`, and `missing_state` ID. Require a unique nonmissing `s` predicting a different nonmissing `t` via `s @ map[a]` within Euclidean distance `0.1`, and a unique `b != a` mapping `t` back within `0.1` of `s`. Otherwise abstain with no fallback.
- **Reused verification read:** During each local read `x -a-> y`, probe only `y -b-> z`. Accept immediately if `z == x`. Otherwise reuse `z`, require `x, y, z, w` all distinct, and accept iff `z -a-> w` and `w -b-> z`.
- **Assumptions:** Single-direction single error and one-to-one relations.
- **Simulated corruption:** One directed `(opaque_action, source)` pair is replaced at local lookup time with a same-role word from triple `(i + 2) % 40`.
- **Known words and fixed triples:** All queries use known words from the 40 fixed training triples.
- **No protection against coherent swaps:** If both directions are consistently corrupted to a coherent swap, neither reciprocal nor inverse-witness probing can detect the error.
- **No global precision change:** Frozen J23 navigator and global signature mapping remain intact.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.latent_inverse
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_latent_inverse.py tests/test_inverse_witness.py
```
