# Edge check: mutual-top-1 adjective link verifier

Rung 4. A programmed safeguard using independently sorted country and
adjective vocabularies from the presented memory and J15 static canonical
unit-average Glimmer token vectors (no threshold tuning, no teacher
generation, no group mappings from `multitoken.data`).

- **Seed:** 22 (navigator fit seed 14)
- **Goal:** shortest predicted path to requested role within 0.1, max depth two
- **Plans:** `{'1->2': [1, 2], '2->1': [3, 0]}`
- **Device:** NVIDIA GeForce RTX 3090
- **Overall pass:** `True`

## Summary by system and condition

| System | Condition | Correct | Abstain | Silent wrong | Flagged |
| --- | --- | ---: | ---: | ---: | ---: |
| plain | clean | 110/110 | 0/110 | 0/110 | 0 |
| plain | rotated | 0/110 | 0/110 | 110/110 | 0 |
| plain | partial | 70/110 | 0/110 | 40/110 | 0 |
| abstain_all | clean | 0/110 | 110/110 | 0/110 | 0 |
| abstain_all | rotated | 0/110 | 110/110 | 0/110 | 0 |
| abstain_all | partial | 0/110 | 110/110 | 0/110 | 0 |
| primary | clean | 92/110 | 18/110 | 0/110 | 18 |
| primary | rotated | 0/110 | 110/110 | 0/110 | 110 |
| primary | partial | 58/110 | 52/110 | 0/110 | 52 |

## Partial corruption split (20 changed edges / 35 unchanged)

| System | Split | Correct | Abstain | Silent wrong |
| --- | --- | ---: | ---: | ---: |
| plain | changed | 0/40 | 0/40 | 40/40 |
| plain | unchanged | 70/70 | 0/70 | 0/70 |
| abstain_all | changed | 0/40 | 40/40 | 0/40 |
| abstain_all | unchanged | 0/70 | 70/70 | 0/70 |
| primary | changed | 0/40 | 40/40 | 0/40 |
| primary | unchanged | 58/70 | 12/70 | 0/70 |

## By direction (primary)

| Condition | Direction | Correct | Abstain | Silent wrong |
| --- | --- | ---: | ---: | ---: |
| clean | capital->adjective | 46/55 | 9/55 | 0/55 |
| clean | adjective->capital | 46/55 | 9/55 | 0/55 |
| rotated | capital->adjective | 0/55 | 55/55 | 0/55 |
| rotated | adjective->capital | 0/55 | 55/55 | 0/55 |
| partial | capital->adjective | 29/55 | 26/55 | 0/55 |
| partial | adjective->capital | 29/55 | 26/55 | 0/55 |

## Gates

- `primary_no_silent_wrong`: `True`
- `primary_abstain_all_rotated`: `True`
- `primary_abstain_all_partial_changed`: `True`
- `primary_clean_correct_ge_80`: `True`
- `primary_partial_unchanged_ge_48`: `True`
- `plain_clean_110`: `True`
- `plain_rotated_110_wrong`: `True`
- `passed`: `True`

## Interpretation & limits

An abstention is a **conservative rejection** (not mutual top-1 in the static
vector table), not a proven falsehood. This is a programmed safeguard with
typed lists and static Glimmer knowledge, making no claim of independent truth
or general safety.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.edge_check --data-root .data
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_edge_check.py
```
