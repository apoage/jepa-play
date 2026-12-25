# Partial state: unambiguous partial action signature inference (J81)

Same single J25 fit (`nav_seed=23`, `visual_seed=25`, `depth=2`),
teacher off, external store off, no data root.
Only `estimate_local` changes (for both source and exemplar), probing all
live actions through the same masked lookup used by execution and returning
the unique learned signature containing all observed successful actions.

- **Device:** NVIDIA GeForce RTX 3090
- **Total queries:** 1200 (240 clean + 960 masked)
- **Segments / visuals:** 1520 / 1520 (matched: `True`, distinct digests: 7)
- **Masked lookup hits:** 480
- **Incorrect emitted facts:** 0
- **Paired vs J80 (`notes/results/local-gap.json`):** recovered `80`, regressions `0`
- **Overall pass:** `True`

## Summary by blocked status

| Bucket | Correct | Abstain | Silent wrong | Total | Incorrect facts |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 240 | 0 | 0 | 240 | 0 |
| masked_blocked | 0 | 320 | 0 | 320 | 0 |
| masked_answerable | 640 | 0 | 0 | 640 | 0 |

## Masked breakdown by hop

| Hop | Correct | Abstain | Silent wrong | Total | Incorrect facts |
| --- | ---: | ---: | ---: | ---: | ---: |
| hop1 | 480 | 160 | 0 | 640 | 0 |
| hop2 | 160 | 160 | 0 | 320 | 0 |

## Masked breakdown by source and blocked status

| Source:status | Correct | Abstain | Silent wrong | Total | Incorrect facts |
| --- | ---: | ---: | ---: | ---: | ---: |
| capital:masked_answerable | 200 | 0 | 0 | 200 | 0 |
| capital:masked_blocked | 0 | 120 | 0 | 120 | 0 |
| country:masked_answerable | 240 | 0 | 0 | 240 | 0 |
| country:masked_blocked | 0 | 80 | 0 | 80 | 0 |
| demonym:masked_answerable | 200 | 0 | 0 | 200 | 0 |
| demonym:masked_blocked | 0 | 120 | 0 | 120 | 0 |

## Gates

- `clean_240_exact`: `True`
- `all_blocked_abstain`: `True`
- `all_answerable_correct`: `True`
- `exact_80_recovered`: `True`
- `zero_regressions`: `True`
- `no_silent_wrong_final`: `True`
- `no_incorrect_emitted_fact`: `True`
- `visual_coverage_complete`: `True`
- `passed`: `True`

## Limitations

- Recovery relies on **prior unique operation patterns**: each remaining single outgoing action from a country uniquely identifies a single learned signature (no competing superset).
- This tests a **simulated read outage** (returning `None` for one directed `(opaque_action, source)` pair at local lookup time), **not** unlearned or corrupted weights.
- All queries use **known words** from the 40 **fixed training triples**.
- The frozen J23 navigator and global signature mapping remain intact; **no general reasoning claim** is made.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.partial_state
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_partial_state.py tests/test_local_gap.py
```
