# Can one country vector answer two different questions?

The [static table test](glimmer.md) supplied the type of answer through its
candidate list. Here the same list contains capitals, other cities and
nationality adjectives. The query supplies a country token and a relation ID.
No prompt parser, JEPA or teacher forward pass is involved. All comparisons
use dequantized Glimmer input embeddings in FP32, 6,656 numbers per row.

## Development experiment

[Code](../../experiments/relations.py) · [Results](relations.json)

For each of 36 countries, use the other 35 to fit a direction from the mean
difference of unit capital and adjective vectors. Add or subtract 0.25 times
the unit direction to the country vector, then rank 93 unit candidate vectors
by dot product. The held-out answers are in the candidate bank only.

Plain country similarity found both answers for 0/36, always choosing the
adjective. The fixed direction found both for 8/36 and got 44/72 individual
questions correct. **Failed** the 60% paired and 15 percentage point improvement
criteria. In an exploratory follow-up each outer fold chose 0.5 by nested
validation, excluding the outer country and its candidates. Both answers were
correct for 18/36. Popular cities from the fitting set recurred as errors.

## Transfer to a separate bank

[Code](../../experiments/transfer.py) · [Results](transfer.json) · [55 new groups](../../tools/ro02_probe/fresh.py)

Freeze all 36 training groups. Classify each new candidate by whichever
prototype has higher cosine similarity. Each prototype is a normalized mean
of unit training vectors for one answer type. Within the requested type,
rank by similarity to the country. No test token appeared in the training
table. All methods use the same 53 available candidate tokens, including
those whose country is unavailable. The roles of the candidates are hidden
from the scorer. The choice of two roles and the candidate list are supplied.

Only **13 of 55** groups had single tokens for all three required names with
the leading space marker. On those 13, the new rule passed the predeclared
thresholds of at least 12 eligible groups, 60% paired accuracy and a 15-point
per-question improvement. This is a small, selected sample.

| Method | Both correct | Questions correct |
| --- | ---: | ---: |
| Country cosine | 0/13 | 13/26 |
| Additive direction, gain 0.5 | 6/13 | 19/26 |
| Filter by predicted type, then country cosine | 11/13 | 24/26 |
| Also add a capital versus other city direction | 9/13 | 22/26 |

Scoring each question independently expands coverage. Filtering raises
capital accuracy from 9/22 to 20/22. Both methods get 23/23 adjectives.
The remaining 65 of 110 possible questions have missing input or target
tokens and are unscored. Across the six eligible same-country city pairs,
all four methods prefer the capital four times. Zurich beats Bern and Glasgow
beats Edinburgh. The improvement comes from finding the right answer type.
Evidence of identifying capital status beyond association is still missing.

## Reproduce

Follow the RO02 house rules. The two jobs read the cached GGUF file and
return selected weights to ignored local storage. Do not commit the exports.
The scorer is deterministic with no random seed. Run from the repository root.

```bash
orch-ro02 jepa-play tools/ro02_probe -o "$PWD/.data/relations" -- 'bash run.sh rows'
orch-ro02 jepa-play tools/ro02_probe -o "$PWD/.data/relations-fresh" -- 'bash run.sh rows fresh'
XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.relations
XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.transfer
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_relations.py
```
