# All-swaps check: exhaustive pairwise adjective transpositions

Rung 4 broader adjective conflict test. Reuses unchanged J22
`edge_check.CheckedMemory` mutual-unique cosine rule with J15 static
canonical unit-average Glimmer token vectors across all
C(55, 2) = 1485 transpositions of the
`atlas-facts.json` adjective column (only that column).

- **Seed:** 29 (lookup layer only, actions 2 and 3; no planning, no teacher)
- **Device:** NVIDIA GeForce RTX 3090
- **Representative cached vs rebuilt checks:** 8/8 matched
- **Overall pass:** `True`

## Summary

| System | Clean fwd (act 2) | Clean inv (act 3) | False fwd (act 2) | False inv (act 3) | Swaps w/ any wrong | Dir mismatches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| primary (J22) | 46/55 | 46/55 | 0/2970 | 0/2970 | 0/1485 | 0 |
| plain (`nav.Memory`) | 55/55 | 55/55 | 2970/2970 | 2970/2970 | - | - |

Descriptive string-only baseline (`prefix4`: 4-char lowercase prefix match, not gated):
- clean retained: 50/55
- false pairs accepted: 2/2970

## Clean losses

9 clean pairs abstained by primary:

- [2] Algeria / Algerian (fwd=False, inv=False)
- [3] Angola / Angolan (fwd=False, inv=False)
- [20] Laos / Laotian (fwd=False, inv=False)
- [23] Libya / Libyan (fwd=False, inv=False)
- [25] Madagascar / Malagasy (fwd=False, inv=False)
- [26] Malta / Maltese (fwd=False, inv=False)
- [30] Namibia / Namibian (fwd=False, inv=False)
- [34] Oman / Omani (fwd=False, inv=False)
- [48] Tunisia / Tunisian (fwd=False, inv=False)

## False acceptances

None (0/2970 in both directions).

## Gates

- `zero_false_accepts_fwd`: `True`
- `zero_false_accepts_inv`: `True`
- `clean_retained_fwd_ge_40`: `True`
- `clean_retained_inv_ge_40`: `True`
- `plain_fwd_accepts_all_2970`: `True`
- `plain_inv_accepts_all_2970`: `True`
- `no_directional_discrepancy`: `True`
- `passed`: `True`

## Assumptions & limits

- **One-to-one & fixed vocabulary:** Every transposition preserves the
  55-to-55 bijection and sorted country/adjective vocabularies, which is why
  the similarity matrix can be precomputed once and reused after explicit
  vocabulary-equality assertions.
- **Dependent pairs:** The 2970 distinct directed false `(country, adjective)`
  pairs come from all C(55, 2) = 1485 swaps tested in both directions. They
  are **not** 2970 (or 5940) independent samples.
- **No extrapolation:** Results apply only to these 55 known names and static
  J15 Glimmer vectors, not to new names, collisions, or non-bijective edits.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.all_swaps --data-root .data
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_all_swaps.py
```
