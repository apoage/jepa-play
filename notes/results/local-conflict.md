# Local conflict: reciprocal guard against plausible wrong names (J82)

J25 system fitted once (`nav_seed=23`, `visual_seed=25`, `depth=2`),
teacher off, external store off, no data root.
Both arms use J81 partial state estimation. The preliminary exact-match implementation missed 160 independent answers and was corrected before this comparison.
J81 answered 880 of 1200 with a missing read. Here the guard answers 560 correctly with a substituted name.
One directed recall replaced with destination-role word from triple `(i + 2) % 40`;
exemplars kept at `(i + 1) % 40`.

- **Device:** NVIDIA GeForce RTX 3090
- **Wrong finals prevented (unguarded - guarded):** 320
- **Lost inverse coverage (unguarded inverse correct - guarded inverse correct):** 320
- **Overall pass:** `True`

## Arm totals and read costs

| Arm | Correct | Abstain | Silent wrong | Incorrect facts | Raw reads (incl. probes) | Guard calls | Guard rejections | Segs/Vis | Visual match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| unguarded | 880 | 0 | 320 | 320 | 11200 | 0 | 0 | 1600/1600 | `True` |
| guarded | 560 | 640 | 0 | 0 | 22960 | 10720 | 960 | 1440/1440 | `True` |

## Summary by category

| Arm | Category | Correct | Abstain | Silent wrong | Total | Incorrect facts |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| unguarded | clean | 240 | 0 | 0 | 240 | 0 |
| unguarded | affected | 0 | 0 | 320 | 320 | 320 |
| unguarded | inverse | 320 | 0 | 0 | 320 | 0 |
| unguarded | independent | 320 | 0 | 0 | 320 | 0 |
| guarded | clean | 240 | 0 | 0 | 240 | 0 |
| guarded | affected | 0 | 320 | 0 | 320 | 0 |
| guarded | inverse | 0 | 320 | 0 | 320 | 0 |
| guarded | independent | 320 | 0 | 0 | 320 | 0 |

## Gates

- `guarded_clean_240_exact`: `True`
- `guarded_affected_all_abstain`: `True`
- `guarded_independent_320_correct`: `True`
- `guarded_no_wrong_final`: `True`
- `guarded_no_incorrect_emitted_fact`: `True`
- `fewer_wrong_finals_ge_240`: `True`
- `visual_coverage_complete_both_arms`: `True`
- `passed`: `True`

## Predeclared weaker coverage requirement and limitations

- **Why inverse coverage is not required:** Under the reciprocal guard, when edge `x -> y` is corrupted to `x -> y'`, the reverse edge `y -> x` also fails reciprocity because `x` no longer points back to `y`. Inverse support is therefore unavailable through the same corrupted lookup, so abstaining on `inverse` (320 queries) is expected and tracked explicitly as lost inverse coverage.
- **Simulated corruption:** One directed `(opaque_action, source)` pair is replaced at local lookup time with a same-role word from triple `(i + 2) % 40`.
- **Known words and fixed triples:** All queries use known words from the 40 fixed training triples.
- **No protection against coherent swaps:** A reciprocal guard only catches asymmetric directed corruption; if both directions are consistently corrupted to a coherent swap, it cannot detect the error.
- **No global precision change:** Frozen J23 navigator and global signature mapping remain intact.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.local_conflict
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_local_conflict.py tests/test_partial_state.py
```
