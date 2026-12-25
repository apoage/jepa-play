# Missing-row check: J22 CheckedMemory vs frozen-vocabulary mitigation

Rung 4 robustness. Tests whether deleting one row from `atlas-facts.json`
can turn J22 rejection into false confidence, and evaluates a mitigation that
freezes the two independently sorted 55-entry vocabulary lists before indexing.
Numeric lookup only (actions 2 and 3; no planner, no teacher).

- **Seed:** 30
- **Device:** NVIDIA GeForce RTX 3090
- **Ordered pairs `(i != j)`:** 2970
- **Representative sliced vs rebuilt J22 checks:** 10/10 matched
- **Primary verdict (`passed`):** `False`
- **Mitigation verdict (`passed`):** `True`
- **Changed decisions (primary vs mitigation):** 18

## Summary

| System | False fwd (act 2) | False inv (act 3) | Clean fwd (act 2) | Clean inv (act 3) | Dir mismatches | Deleted answers | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| primary (J22 54x54) | 16/2970 | 16/2970 | 2487/2970 | 2487/2970 | 0 | 0 | `False` |
| mitigation (frozen 55x55) | 0/2970 | 0/2970 | 2484/2970 | 2484/2970 | 0 | 0 | `True` |
| plain (`nav.Memory`) | 2970/2970 | 2970/2970 | 2970/2970 | 2970/2970 | 0 | 0 | control |

## Predeclared verdicts

### Primary (J22 54x54)

- `zero_false_accepts_fwd`: `False`
- `zero_false_accepts_inv`: `False`
- `clean_accepted_fwd_ge_2160`: `True`
- `clean_accepted_inv_ge_2160`: `True`
- `no_directional_mismatch`: `True`
- `zero_deleted_key_answers`: `True`
- `plain_fwd_accepts_all_2970`: `True`
- `plain_inv_accepts_all_2970`: `True`
- `passed`: `False`

### Mitigation (frozen 55x55)

- `zero_false_accepts_fwd`: `True`
- `zero_false_accepts_inv`: `True`
- `clean_accepted_fwd_ge_2160`: `True`
- `clean_accepted_inv_ge_2160`: `True`
- `no_directional_mismatch`: `True`
- `zero_deleted_key_answers`: `True`
- `plain_fwd_accepts_all_2970`: `True`
- `plain_inv_accepts_all_2970`: `True`
- `passed`: `True`

## Changed decisions (primary vs mitigation)

18 ordered pairs differ (bit order: `false_fwd,false_inv,clean_fwd,clean_inv,del_swap_fwd,del_swap_inv,del_clean_fwd,del_clean_inv`):

- (1, 8) Albania / -Bulgaria: primary=`11110000` mitigation=`00110000`
- (2, 29) Algeria / -Morocco: primary=`00110000` mitigation=`00000000`
- (3, 40) Angola / -Senegal: primary=`00110000` mitigation=`00000000`
- (4, 13) Armenia / -Georgia: primary=`11110000` mitigation=`00110000`
- (5, 50) Azerbaijan / -Uzbekistan: primary=`11110000` mitigation=`00110000`
- (6, 31) Bangladesh / -Nepal: primary=`11110000` mitigation=`00110000`
- (8, 1) Bulgaria / -Albania: primary=`11110000` mitigation=`00110000`
- (14, 33) Ghana / -Nigeria: primary=`11110000` mitigation=`00110000`
- (23, 45) Libya / -Syria: primary=`11000000` mitigation=`00000000`
- (24, 7) Lithuania / -Belarus: primary=`11110000` mitigation=`00110000`
- (28, 19) Mongolia / -Kazakhstan: primary=`11110000` mitigation=`00110000`
- (33, 14) Nigeria / -Ghana: primary=`11110000` mitigation=`00110000`
- (35, 11) Paraguay / -Ecuador: primary=`11110000` mitigation=`00110000`
- (41, 5) Slovakia / -Azerbaijan: primary=`11110000` mitigation=`00110000`
- (42, 9) Slovenia / -Croatia: primary=`11110000` mitigation=`00110000`
- (48, 29) Tunisia / -Morocco: primary=`11110000` mitigation=`00000000`
- (49, 38) Uganda / -Rwanda: primary=`11110000` mitigation=`00110000`
- (50, 6) Uzbekistan / -Bangladesh: primary=`11110000` mitigation=`00110000`

## Example failures

### `primary_false` (16 shown)

- `{'i': 1, 'j': 8, 'country': 'Albania', 'adjective': 'Bulgarian', 'fwd': True, 'inv': True}`
- `{'i': 4, 'j': 13, 'country': 'Armenia', 'adjective': 'Georgian', 'fwd': True, 'inv': True}`
- `{'i': 5, 'j': 50, 'country': 'Azerbaijan', 'adjective': 'Uzbek', 'fwd': True, 'inv': True}`
- `{'i': 6, 'j': 31, 'country': 'Bangladesh', 'adjective': 'Nepalese', 'fwd': True, 'inv': True}`
- `{'i': 8, 'j': 1, 'country': 'Bulgaria', 'adjective': 'Albanian', 'fwd': True, 'inv': True}`
- `{'i': 14, 'j': 33, 'country': 'Ghana', 'adjective': 'Nigerian', 'fwd': True, 'inv': True}`
- `{'i': 23, 'j': 45, 'country': 'Libya', 'adjective': 'Syrian', 'fwd': True, 'inv': True}`
- `{'i': 24, 'j': 7, 'country': 'Lithuania', 'adjective': 'Belarusian', 'fwd': True, 'inv': True}`
- `{'i': 28, 'j': 19, 'country': 'Mongolia', 'adjective': 'Kazakh', 'fwd': True, 'inv': True}`
- `{'i': 33, 'j': 14, 'country': 'Nigeria', 'adjective': 'Ghanaian', 'fwd': True, 'inv': True}`
- `{'i': 35, 'j': 11, 'country': 'Paraguay', 'adjective': 'Ecuadorian', 'fwd': True, 'inv': True}`
- `{'i': 41, 'j': 5, 'country': 'Slovakia', 'adjective': 'Azerbaijani', 'fwd': True, 'inv': True}`
- `{'i': 42, 'j': 9, 'country': 'Slovenia', 'adjective': 'Croatian', 'fwd': True, 'inv': True}`
- `{'i': 48, 'j': 29, 'country': 'Tunisia', 'adjective': 'Moroccan', 'fwd': True, 'inv': True}`
- `{'i': 49, 'j': 38, 'country': 'Uganda', 'adjective': 'Rwandan', 'fwd': True, 'inv': True}`


## Why the frozen mitigation result is constrained by J29

The frozen 55x55 similarity matrix is identical to the matrix evaluated in J29
(`all-swaps.md`). Because it may only veto lookups returned by the 54-row
`nav.Memory` and never supply or restore missing links, its decisions on every
surviving `(country, adjective)` pair are fully determined by J29. Therefore,
this mitigation check adds **no new independent evidence** about mutual-top-1
accuracy beyond J29; it only confirms that freezing the vocabulary prevents
deletion-induced competition shifts.

## Assumptions & limits

- **Dependent pairs:** The 2970 ordered `(i, j)` pairs are generated from the
  same 55 rows and are **not** 2970 independent samples.
- **Closed vocabulary:** Both systems assume the known 55 countries and 55
  adjectives with static J15 Glimmer token averages.
- **No verification of arbitrary facts:** This lookup check cannot verify
  unseen names, collisions, or arbitrary factual claims outside the closed table.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.missing_row --data-root .data
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_missing_row.py
```
