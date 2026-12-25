# Map-derived state probes: stop probing when learned maps identify a unique source (J85)

J25 system fitted once (`nav_seed=23`, `visual_seed=25`, `depth=2`),
teacher off, external store off, no data root.
Exact same 1200 cases as J84 with `(i + 2) % 40` destination substitution
and `(i + 1) % 40` exemplar, reusing J84 latent inverse choices and guard.

- **Device:** NVIDIA GeForce RTX 3090
- **Tolerance:** `0.1` (Euclidean)
- **Primary (early exit) vs J84:** 1200 / 1200 matches, raw reads `12640` (J84: `17280`, ratio: `0.7315`, saved: `4640`)
- **Exhaustive control vs J84:** 1200 / 1200 matches, raw reads `17280` (ratio: `1.0`)
- **Probe counts:** primary `5920` probes (`2240` early exits), exhaustive `9600` probes
- **Overall pass:** `True`

## Action candidate source sets (from frozen navigator)

| Opaque action | Chosen inverse | Candidate sources | Match count |
| ---: | ---: | --- | ---: |
| 0 | 1 | [0] | 1 |
| 1 | 0 | [1] | 1 |
| 2 | 3 | [1] | 1 |
| 3 | 2 | [2] | 1 |

## Arm comparison

| Arm | Correct | Abstain | Silent wrong | Incorrect facts | Raw reads | Probes | Early exits | Visual IDs match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| primary (early exit) | 880 | 320 | 0 | 0 | 12640 | 5920 | 2240 | `True` |
| exhaustive control | 880 | 320 | 0 | 0 | 17280 | 9600 | 0 | `True` |

## Primary summary by category

| Category | Correct | Abstain | Silent wrong | Total | Incorrect facts |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 240 | 0 | 0 | 240 | 0 |
| affected | 0 | 320 | 0 | 320 | 0 |
| inverse | 320 | 0 | 0 | 320 | 0 |
| independent | 320 | 0 | 0 | 320 | 0 |

## Gates

- `primary_clean_240_exact`: `True`
- `primary_affected_320_abstain`: `True`
- `primary_independent_320_correct`: `True`
- `primary_inverse_320_correct`: `True`
- `primary_total_880_correct`: `True`
- `exhaustive_total_880_correct`: `True`
- `primary_matches_all_j84`: `True`
- `exhaustive_matches_all_j84`: `True`
- `no_wrong_final`: `True`
- `no_incorrect_emitted_fact`: `True`
- `exhaustive_raw_reads_eq_17280`: `True`
- `primary_raw_reads_le_85pct_j84`: `True`
- `visual_coverage_complete`: `True`
- `passed`: `True`

## Method and limitations

- **No signature table at inference:** Candidate source states per opaque action are derived solely from frozen navigator `codes`, `maps`, and `missing_state` ID. No `unique_sigs`, word states, permutation, gold, or training traces are used for selection; only vocab membership is checked.
- **Order dependence:** Probing in ascending opaque action ID means early exit cost depends on which opaque IDs map to the word's outgoing transitions. Different action permutations change read savings even when the final intersected state is identical.
- **Single-direction single error and fixed triples:** Results rely on the J84 corruption model (one directed `(opaque_action, source)` pair replaced with a same-role word from triple `(i + 2) % 40`) across the 40 fixed training triples.
- **Disjoint successful actions:** If a word has an unexpected successful guarded action whose candidate set is disjoint from the true state's set, the intersection becomes empty in the exhaustive control, whereas early exit may stop before seeing that conflicting action.
- **No protection against coherent swaps:** If both directions are consistently corrupted to a coherent swap, the guard accepts the corrupted edge and state probing cannot detect it.
- **No global precision change:** Frozen navigator and local lookup semantics are unchanged. No wall-time claim is made.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.state_probes
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_state_probes.py tests/test_latent_inverse.py
```
