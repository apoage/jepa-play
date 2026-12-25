# Reciprocal extra-link contradiction challenge for J85 early-exit probes (J86)

J25 system fitted once (`nav_seed=23`, `visual_seed=25`, `depth=2`),
teacher off, external store off, no data root.
Tests whether J85 `early` exit hides a contradictory role when reciprocal false
links are **added** in otherwise empty slots without overwriting original links.

- **Device:** NVIDIA GeForce RTX 3090
- **Primary (early exit) passed:** `False`
- **Paired primary vs exhaustive:** `560` / `880` matches, transitions: `{'correct_to_correct': 240, 'abstain_to_abstain': 320, 'correct_unflagged_to_abstain': 320}`
- **Raw reads:** primary `7280` (probes `3760`, early exits `1760`), exhaustive `10720` (probes `7040`)

## Arm comparison

| Arm | Clean correct | Conflict abstain | Conflict correct-unflagged | Conflict incorrect | Incorrect facts | Empty-intersection abstains | Visual IDs match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| primary (early) | 240/240 | 320/640 | 320 | 0 | 80 | 0 | `True` |
| exhaustive | 240/240 | 640/640 | 0 | 0 | 0 | 640 | `True` |

## Gates (primary arm)

- `primary_clean_240_exact`: `True`
- `primary_conflict_640_abstain`: `False`
- `primary_no_wrong_final`: `True`
- `primary_no_incorrect_emitted_fact`: `False`
- `primary_visual_coverage_complete`: `True`
- `passed`: `False`

## Method and limitations

- **Synthetic reciprocal insertions:** For each triple `i` and directed adjacent edge `r->s` in `ADJ_EDGES`, `x=triple[i][s]` and `y=triple[(i+2)%40][r]` are linked reciprocally (`x -act(r->s)-> y` and `y -act(s->r)-> x`) in empty slots without removing any original link.
- **Fixed roles and ascending probe order:** Probing runs in ascending opaque action ID across the 40 fixed training triples with fixed `(i+1)%40` exemplars. Outcomes depend on which opaque action IDs fire first.
- **Independent of coherent swaps:** This tests additive contradictory roles, not coherent bidirectional swaps of existing triples.
- **No general safety claims:** Results apply only to this synthetic graph corruption and single-seed fit.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.extra_links
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_extra_links.py tests/test_state_probes.py
```
