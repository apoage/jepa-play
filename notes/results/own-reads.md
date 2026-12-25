# Formulating retrieval operations from two untyped names

Rung 5 experiment ([script](../../experiments/own_reads.py), [scores and traces](own-reads.json), [tests](../../tests/test_own_reads.py)). Replaces supplied source/target role IDs from [harvest](harvest.md) with a query name and one unrelated example name of the desired answer kind.

- **Seed** for the learner and environment is `23` (`np.random.default_rng(23).permutation(4)` -> `[2, 3, 1, 0]`, used by the environment and scorer, hidden from the learner)
- **Model**: anonymous states from lexicographically sorted success-operation signatures (`[[0], [1, 2], [3]]`), `missing` sink, `width=16`, `ridge=1e-4`, JAX linear map fitting via `nav.Navigator`
- **State estimator**: nearest unit class centroid over J18 isolated contextual vectors centered on the 120 unique training triple names only; ties and unknowns abstain
- **Goal rule**: shortest non-empty predicted path to inferred exemplar state within `0.1`, `depth <= 2`
- **Evaluation**: all 6 ordered column pairs across 55 `atlas-facts.json` triples (330 tasks, 110 two-hop), scored against `FRESH`, teacher off
- **Device**: `NVIDIA GeForce RTX 3090`

The typed oracle uses the original harvest seed 14. The wrong exemplar changes the requested goal. Its zero counts measure agreement with the original goal.

## Results

| Arm | Folded / 330 | Strict / 330 | Missing | Two-hop / 110 | Exact plans / 330 | No off-plan reads |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| main | 316 | 316 | 14 | 105 | 316 | True |
| disconnected | 0 | 0 | 330 | 0 | 316 | True |
| depth1 | 211 | 211 | 119 | 0 | 211 | True |
| wrong_exemplar | 0 | 0 | 14 | 0 | 0 | True |
| typed_oracle | 330 | 330 | 0 | 110 | - | - |

## Gates

**PASSED all 8/8 gates.**

- `main_folded_ge_280`: True (316)
- `main_two_hop_ge_90`: True (105)
- `main_exact_plans_ge_280`: True (316)
- `wrong_exemplar_le_10`: True (0)
- `depth1_two_hop_zero`: True (0)
- `disconnected_all_abstain`: True (330)
- `no_off_plan_reads`: True
- `typed_oracle_330`: True (330)

## Limitations

Tests query generation by example within four fixed opaque operations only; no free-text understanding, arbitrary tool invention, or verification layer. Fourteen tasks abstained due to misclassified or tied entity-type centroids. No claim beyond these 55 previously seen groups.

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.own_reads --data-root .data
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_own_reads.py
```
