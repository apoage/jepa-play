# Checked live retrieval stream (J28)

R4 integration into J25 (`live_expression.query_live` and `ExpressionStream`, teacher off).
Combines J27 positive-support capital verification (strict `>`, missing vector refuses)
and J22 mutual-top-1 adjective verification against a J22-only control.

- **Extra seed:** `28` (J25 nav seed `23`, visual seed `25`)
- **Device:** `NVIDIA GeForce RTX 3090`
- **Goal rule:** shortest predicted path to requested role within 0.1, max depth 2
- **Capital probe cutoff:** `0.203628` (midpoint `0.053664`, 2nd smallest LOO `0.203628`)
- **Overall pass:** `True`

## Summary across arms and stores

| Arm | Store | Correct | Abstain | Wrong | Bad edges | 2-hop ok | Affected abst | Visuals ok |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| checked | clean | 245/330 | 85/330 | 0/330 | 0/331 | 74/110 | 0/0 | `True` |
| checked | capital_only | 87/330 | 243/330 | 0/330 | 0/130 | 0/110 | 184/184 | `True` |
| checked | adjective_only | 84/330 | 246/330 | 0/330 | 0/127 | 0/110 | 220/220 | `True` |
| checked | both | 0/330 | 330/330 | 0/330 | 0/0 | 0/110 | 312/312 | `True` |
| j22_only | clean | 283/330 | 47/330 | 0/330 | 0/380 | 89/110 | 0/0 | `True` |
| j22_only | capital_only | 114/330 | 47/330 | 169/330 | 174/380 | 10/110 | 15/184 | `True` |
| j22_only | adjective_only | 107/330 | 223/330 | 0/330 | 0/161 | 0/110 | 220/220 | `True` |
| j22_only | both | 17/330 | 223/330 | 90/330 | 136/161 | 0/110 | 222/312 | `True` |

## Unaffected subsets (checked)

- `capital_only` country-adjective: **87/110**
- `adjective_only` country-capital: **84/110**

## How refusals are scored

An affected path requires abstention. Any answer on that path is wrong, even if
the name matches the original country or adjective. For example, a rival city
can point back to its actual country through a false inverse capital link.

The initial scorer ignored this requirement. In the capital-only control it
counted 82 mismatched answers, below the control gate of 150. Applying the specified refusal rule gives 169 wrong answers. The JSON preserves both measures. Bad edges count individual steps separately.

## Gates

- `checked_zero_incorrect_edges`: `True`
- `checked_zero_wrong_answers`: `True`
- `checked_all_affected_abstain`: `True`
- `checked_clean_ge_215`: `True`
- `checked_clean_two_hop_ge_55`: `True`
- `checked_capital_only_country_adj_ge_75`: `True`
- `checked_adjective_only_country_cap_ge_75`: `True`
- `checked_both_affected_no_answers`: `True`
- `j22_only_capital_only_wrong_ge_150`: `True`
- `j22_only_clean_reproduces_283`: `True`
- `all_visual_ids_match`: `True`
- `passed`: `True`

## Limitations & Disclosures

- Reuses the 55-country FRESH evaluation set and offline Glimmer prompt vectors (`.data/relation-cue/pairs.npz`). Glimmer encoded each candidate claim offline. We also reuse isolated name vectors and static token vectors. No teacher runs during evaluation.
- The 9 untouched capitals remain true but unsupported (no exported prompt vector) and are refused by `checked`.
- Corruption scope is limited to rival capital substitution and +1 adjective rotation on fixed templates.
- No default demo behavior was changed.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.checked_stream --data-root .data
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_checked_stream.py
```
