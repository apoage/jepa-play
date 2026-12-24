# What happens when we include all 55 countries?

The [single-token comparison](relations.md) could score only 45 of 110
questions. We now include every question by pooling normalized Glimmer token
rows, using the official tokenizer with a leading space. We checked all 1,484
requested token IDs against the Q4_K file and matched overlapping single-token
rows with their previous exports. No transformer forward pass is needed here.

[Experiment](../../experiments/multitoken.py) · [Scores](multitoken.json)

We fit on all 40 original groups and score the same 55 follow-up groups.
There are 156 distinct candidates, up from 53. Changes in the training set
and candidate pool also affect performance. This is a coverage test on familiar
data. It does not provide an independent validation of the previous result.

| Scoring rule | Capitals / 55 | Adjectives / 55 | Both / 55 | Capital beats another local city / 46 |
| --- | ---: | ---: | ---: | ---: |
| Country cosine | 3 | 44 | 0 | 36 |
| Filter by predicted type, then cosine | 25 | 46 | 24 | 32 |
| Also add a capital direction | 20 | 46 | 19 | 31 |
| Provide true answer types, then cosine | 27 | 46 | 25 | 36 |
| Average surface forms, filter by predicted type | 2 | 35 | 2 | 23 |

**Failed both criteria.** The multiple-form arm averaged across case, accent
and leading-space variants. Its type classification improved from 116 to 138
of 156, but country matching deteriorated. For the standard form, filtering
finds 20 of 22 capitals with single-token inputs and targets, versus 5 of 33
where either needs multiple pieces. Even supplying the true candidate type only
raises the second count to 7. Naively averaging token vectors loses information
needed to identify specific names. The city-direction adjustment did not improve
on the original cosine in direct comparisons.

## Reproduction

Use the original exports in [the previous experiment](relations.md). Keep
the [pinned Glimmer tokenizer](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/tokenizer.json)
at `.data/glimmer-tokens/tokenizer.json`. The preparation script verifies the
digest. Use the existing teacher environment with tokenizers 1.0.0. RO02
requires its usual off-hours window and the already cached GGUF.

```bash
.venv-teacher/bin/python tools/prepare_names.py
stage=$(mktemp -d)
cp tools/ro02_probe/{run.sh,pieces.py} .data/glimmer-tokens/requested.json "$stage/"
orch-ro02 jepa-play "$stage" -o "$PWD/.data/glimmer-tokens" -- 'bash run.sh pieces'
XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.multitoken
```
