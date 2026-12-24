# Does squared piece-length weighting rescue multi-token names?

Rung 1 round 1 exploratory comparison against [J15's naive uniform average](multitoken.md)
on the same previously seen 40 training triples, 55 evaluation groups, and 156
candidates. Seed: `None`, gain: `0.5`, deterministic, no planning. Ties count as
wrong.

[Experiment](../../experiments/piece_length.py) · [Scores](piece-length.json)

## Method

All arms use only the first (space-prefixed canonical) tokenization.

- **uniform**: existing J15 unit-piece mean (`multitoken.pool(..., multi=False)`).
- **length_squared**: each unit-normalized piece weighted by squared length of
  its byte-level alphabet surface in code points after removing a single leading
  `Ġ` marker (minimum 1), then unit-normalized.
- **reversed**: same squared weights reversed within each name.

Train and evaluation full entity names are disjoint. **7** canonical subword token
IDs are shared between train and evaluation names.

## Results (routed scoring)

| Arm | Multi-piece capitals / 33 | Single-piece capitals / 22 | Adjectives / 55 | Both / 55 | Type / 156 |
| --- | ---: | ---: | ---: | ---: | ---: |
| uniform | 5 | 20 | 46 | 24 | 116 |
| length_squared | 3 | 18 | 43 | 20 | 125 |
| reversed | 3 | 20 | 42 | 20 | 111 |

### Paired vs uniform (descriptive exact two-sided binomial sign test)

| Arm | Split | Gains | Losses | Discordances | p |
| --- | --- | ---: | ---: | ---: | ---: |
| length_squared | capital_multiple | 0 | 2 | 2 | 0.500 |
| length_squared | capital_single | 0 | 2 | 2 | 0.500 |
| length_squared | capital_all | 0 | 4 | 4 | 0.125 |
| length_squared | adjective_all | 2 | 5 | 7 | 0.453 |
| reversed | capital_multiple | 0 | 2 | 2 | 0.500 |
| reversed | capital_single | 0 | 0 | 0 | 1.000 |
| reversed | capital_all | 0 | 2 | 2 | 0.500 |
| reversed | adjective_all | 1 | 5 | 6 | 0.219 |

## Verdict

**FAILED all four gates.**

- `capital_multiple >= 9/33`: False (3/33)
- `capital_multiple - reversed >= 2`: False (3 - 3 = 0)
- `capital_single >= 19/22`: False (18/22)
- `adjective >= 44/55`: False (43/55)

Type classification improved from 116 to 125 of 156, but both multi-piece and
single-piece capital retrieval and adjective retrieval regressed relative to
uniform pooling. No claim beyond these 55 previously seen groups.

## Reproduction

Use the [J15 exports](multitoken.md#reproduction) from the checkout root.

```bash
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_piece_length.py
XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.piece_length --data-root .data
```
