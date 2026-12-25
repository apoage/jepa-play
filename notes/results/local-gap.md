# Local gap: selective abstention under simulated recall outage (J80)

J25 system fitted once (`nav_seed=23`, `visual_seed=25`, `depth=2`),
teacher off, external store off, no data root.

- **Device:** NVIDIA GeForce RTX 3090
- **Total queries:** 1200 (240 clean + 960 masked)
- **Segments / visuals:** 1520 / 1520 (matched: `True`, distinct digests: 7)
- **Masked lookup hits:** 400
- **Incorrect emitted facts:** 0
- **Overall pass:** `False`

## Summary by blocked status

| Bucket | Correct | Abstain | Silent wrong | Total | Incorrect facts |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 240 | 0 | 0 | 240 | 0 |
| masked_blocked | 0 | 320 | 0 | 320 | 0 |
| masked_answerable | 560 | 80 | 0 | 640 | 0 |

## Masked breakdown by hop

| Hop | Correct | Abstain | Silent wrong | Total | Incorrect facts |
| --- | ---: | ---: | ---: | ---: | ---: |
| hop1 | 400 | 240 | 0 | 640 | 0 |
| hop2 | 160 | 160 | 0 | 320 | 0 |

## Masked breakdown by source and blocked status

| Source:status | Correct | Abstain | Silent wrong | Total | Incorrect facts |
| --- | ---: | ---: | ---: | ---: | ---: |
| capital:masked_answerable | 200 | 0 | 0 | 200 | 0 |
| capital:masked_blocked | 0 | 120 | 0 | 120 | 0 |
| country:masked_answerable | 160 | 80 | 0 | 240 | 0 |
| country:masked_blocked | 0 | 80 | 0 | 80 | 0 |
| demonym:masked_answerable | 200 | 0 | 0 | 200 | 0 |
| demonym:masked_blocked | 0 | 120 | 0 | 120 | 0 |

## Gates

- `clean_240_exact`: `True`
- `all_blocked_abstain`: `True`
- `answerable_ge_608`: `False`
- `no_silent_wrong_final`: `True`
- `no_incorrect_emitted_fact`: `True`
- `visual_coverage_complete`: `True`
- `passed`: `False`

## Limitations

- This tests a **simulated read outage** (returning `None` for one directed `(opaque_action, source)` pair at local lookup time), **not** unlearned or corrupted weights.
- All queries use **known words** from the 40 **fixed training triples**.
- The frozen J23 navigator and global signature mapping remain intact; **no general reasoning claim** is made.
- Goal exemplars are fixed unrelated words from the next triple cyclically (`(i + 1) % 40`).

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.local_gap
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_local_gap.py tests/test_live_expression.py
```
