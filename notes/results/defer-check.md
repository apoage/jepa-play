# Deferred value verification: separate action availability from value verification (J87)

J25 system fitted once (`nav_seed=23`, `visual_seed=25`, `depth=2`),
teacher off, external store off, no data root.
Same name-blind presence-only policy (no mode input) run on BOTH J85 1200
substitution/clean cases and J86 880 reciprocal extra-link/clean cases.

- **Device:** NVIDIA GeForce RTX 3090
- **All gates passed:** `True`

## Results vs exhaustive and early arms

| Suite | Deferred outcome | Incorrect facts | Raw calls (deferred) | vs Exhaustive | vs Early | Visual IDs match |
| --- | --- | ---: | ---: | --- | --- | --- |
| J85 (1200) | 880 correct / 320 abstain / 0 wrong | 0 | 13600 | 78.7% of 17280 (1200/1200 match) | 107.6% of 12640 (1200/1200 match) | `True` |
| J86 (880) | 240 clean / 640 conflict abstain / 0 wrong | 0 | 7040 | 65.7% of 10720 (880/880 match) | 96.7% of 7280 (560/880 match) | `True` |

## Probe and guard accounting

- **J85:** probes `9600`, successes `3200`, empty-intersection early stops `0`, guard calls `1520` (reciprocal `880`, witness `320`, reject `320`).
- **J86:** probes `6400`, successes `2880`, empty-intersection early stops `640`, guard calls `320` (reciprocal `320`, witness `0`, reject `0`).

## Paired transitions

- **J85 vs exhaustive:** `{'correct_to_correct': 880, 'abstain_to_abstain': 320}`
- **J85 vs early:** `{'correct_to_correct': 880, 'abstain_to_abstain': 320}`
- **J86 vs exhaustive:** `{'correct_to_correct': 240, 'abstain_to_abstain': 640}`
- **J86 vs early:** `{'correct_to_correct': 240, 'abstain_to_abstain': 320, 'abstain_to_correct_unflagged': 320}`

## Gates

- `j85_reproduces_exhaustive_all_1200`: `True`
- `j85_880_correct_320_affected_abstain`: `True`
- `j86_reproduces_exhaustive_all_880`: `True`
- `j86_240_clean_correct_640_conflict_abstain`: `True`
- `zero_wrong_finals_both`: `True`
- `zero_incorrect_emitted_facts_both`: `True`
- `visual_coverage_complete_both`: `True`
- `j85_raw_calls_le_85pct_exhaustive`: `True`
- `j86_raw_calls_le_85pct_exhaustive`: `True`
- `passed`: `True`

## Assumptions and limitations

- **Known words and fixed triples:** Probing assumes vocab membership is known and evaluates on the 40 fixed training triples with fixed `(i+1)%40` exemplars.
- **Attack families:** Covers J85 single-edge substitutions and J86 reciprocal extra-link insertions in empty slots only.
- **No protection against coherent swaps:** Bidirectional coherent swaps of existing triples preserve action availability and inverse reciprocity, so this policy does not protect against them.
- **No wall-time claims:** Comparisons count raw lookup calls only; no wall-clock latency claim is made.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.defer_check
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_defer_check.py tests/test_extra_links.py tests/test_state_probes.py
```
