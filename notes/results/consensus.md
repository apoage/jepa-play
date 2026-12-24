# Can alternate spellings select informative canonical fragments?

Rung 1 round 2 exploratory comparison against [J15's naive uniform average](multitoken.md)
on the same previously seen 40 training triples, 55 evaluation groups, and 156
candidates. Seed: `None`, gain: `0.5`, temperature: `0.05`, deterministic, no
planning. Ties count as wrong.

[Experiment](../../experiments/consensus.py) · [Scores](consensus.json)

## Method

All arms use only the first (space-prefixed canonical) tokenization as values.
No tuning and no candidate, role, or label access are used in composition.

- **uniform**: existing J15 unit-piece mean (`multitoken.pool(..., multi=False)`).
- **consensus**: for each unit-normalized canonical piece with token ID `t`,
  compute its cosine with the unit-normalized mean of the other unit-normalized
  piece vectors in each alternative tokenization (excluding any occurrence of `t`
  from that alternative, skipping empty alternatives). Average those cosines
  over nonempty alternatives (`0.0` if none). Apply softmax at temperature
  `0.05` across canonical positions and unit-normalize the weighted sum of unit
  canonical values.
- **reversed**: same consensus weights reversed within each canonical name.

Train and evaluation full entity names are disjoint. **7** canonical subword token
IDs are shared between train and evaluation names. **122** of **371** names
received non-uniform consensus weights.

## Results (routed scoring)

| Arm | Multi-piece capitals / 33 | Single-piece capitals / 22 | Adjectives / 55 | Both / 55 | Type / 156 |
| --- | ---: | ---: | ---: | ---: | ---: |
| uniform | 5 | 20 | 46 | 24 | 116 |
| consensus | 2 | 20 | 35 | 17 | 110 |
| reversed | 1 | 20 | 38 | 19 | 122 |

### Paired vs uniform (descriptive exact two-sided binomial sign test)

| Arm | Split | Gains | Losses | Discordances | p |
| --- | --- | ---: | ---: | ---: | ---: |
| consensus | capital_multiple | 0 | 3 | 3 | 0.250 |
| consensus | capital_single | 0 | 0 | 0 | 1.000 |
| consensus | capital_all | 0 | 3 | 3 | 0.250 |
| consensus | adjective_all | 0 | 11 | 11 | 0.001 |
| reversed | capital_multiple | 0 | 4 | 4 | 0.125 |
| reversed | capital_single | 0 | 0 | 0 | 1.000 |
| reversed | capital_all | 0 | 4 | 4 | 0.125 |
| reversed | adjective_all | 1 | 9 | 10 | 0.021 |

## Verdict

**FAILED three of four gates.**

- `capital_multiple >= 9/33`: False (2/33)
- `capital_multiple - reversed >= 2`: False (2 - 1 = 1)
- `capital_single >= 19/22`: True (20/22)
- `adjective >= 44/55`: False (35/55)

Single-piece capitals were unchanged (20/22), but consensus weighting dropped
multi-piece capitals from 5/33 to 2/33 (0 gains, 3 losses) and dropped
adjectives from 46/55 to 35/55 (0 gains, 11 losses, exact two-sided sign test
`p = 0.001`). Reversed consensus also degraded both splits. No claim of
generalization beyond these 55 previously seen groups.

## Reproduction

Use the [J15 exports](multitoken.md#reproduction) from the checkout root.

```bash
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_consensus.py
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.consensus --data-root .data
```
