# Inverse-witness guard: recovering valid reverse reads after one corrupted destination (J83)

J25 system fitted once (`nav_seed=23`, `visual_seed=25`, `depth=2`),
teacher off, external store off, no data root.
Exact same 1200 cases as J82 with `(i + 2) % 40` destination substitution
and `(i + 1) % 40` exemplar, using J81 partial state estimation for both source and exemplar.

- **Device:** NVIDIA GeForce RTX 3090
- **Paired abstain-to-correct vs J82:** 320 (regressions: 0)
- **Raw read calls (incl. probes):** 28840 (J82 guarded: 22960, delta: +5880)
- **Guard calls:** 10960 (reciprocal accepts: 3440, witness accepts: 640, rejections: 480)
- **Overall pass:** `True`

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
- `exactly_320_abstain_to_correct_no_regressions`: `True`
- `no_wrong_final`: `True`
- `no_incorrect_emitted_fact`: `True`
- `visual_coverage_complete`: `True`
- `passed`: `True`

## Method and limitations

- **Explicit structural heuristic:** For a local read `x -a-> y`, accept if reciprocal (some opaque action on `y` returns `x`, as in J82). Otherwise require some opaque `b != a` with `y -b-> z`, `z -a-> w`, `w -b-> z` and `x, y, z, w` all distinct.
- **Assumptions:** One-direction single error and one-to-one relations.
- **Simulated corruption:** One directed `(opaque_action, source)` pair is replaced at local lookup time with a same-role word from triple `(i + 2) % 40`.
- **Known words and fixed triples:** All queries use known words from the 40 fixed training triples.
- **No protection against coherent swaps:** If both directions are consistently corrupted to a coherent swap, neither reciprocal nor inverse-witness probing can detect the error.
- **No global precision change:** Frozen J23 navigator and global signature mapping remain intact.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.inverse_witness
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_inverse_witness.py tests/test_local_conflict.py
```
