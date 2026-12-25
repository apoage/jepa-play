# Does the teacher represent whether a city is a country's capital?

Rung 2 round 2 comparison on the 46 same-country city pairs from `FRESH` (40
training pairs, 46 evaluation pairs with an alternative). This tests
pair-specific offline extraction and incurs teacher inference once per candidate
pair and cue (516 prompts total). No claim about a stand-alone learned relation
or open-world retrieval.

Seed: `20`, goal rule: `none`, deterministic, no planning. Strict ties count
as wrong in all arms. Device: `NVIDIA GeForce RTX 3090`.
Prompt export SHA256: `3e66730716bf9fa239201d12103f5a08c0593af8d710d8b98828c30f0369c9b2`.
Train/eval full entity names are disjoint (160 vs 211). Shared canonical
subwords: **7**.

[Experiment](../../experiments/relation_cue.py) · [Scores](relation-cue.json)

## Method

No tuning. For each cue separately, raw embedding rows from
`.data/relation-cue/pairs.npz` are unit-normalized. `D = unit(mean(norm(pos) -
norm(neg)))` is fit on the 40 matched training pairs only. Candidate pairs are
presented in sorted order before scoring by dot product with `D`.

- **primary**: capital prompt (`Is {city} the capital of {country}? Answer yes or no.\nAnswer:`) scored with `D_capital`.
- **association**: neutral prompt (`Is {city} associated with {country}? Answer yes or no.\nAnswer:`) scored with its own `D_assoc`.
- **wrong_country**: wrong-country capital prompt (cyclic country shift) scored with `D_capital`.
- **shuffled**: capital prompt scored with `D_shuf` using `np.random.default_rng(20).choice([-1, 1], size=40)`.
- **j19_s_only**: saved J19 `s_only` (`36/46`).
- **j19_primary**: saved J19 `primary` (`39/46`).

Subgroups: **19** equal-token-count pairs, **27** unequal-token-count pairs.

## Results

| Arm | All / 46 | Equal tokens / 19 | Unequal tokens / 27 |
| --- | ---: | ---: | ---: |
| primary | 46 | 19 | 27 |
| association | 41 | 18 | 23 |
| wrong_country | 7 | 3 | 4 |
| shuffled | 0 | 0 | 0 |
| j19_s_only | 36 | 13 | 23 |
| j19_primary | 39 | 15 | 24 |

Where J19 `s_only` was wrong (10 pairs), **primary** got **10/10** correct.

### Paired primary vs each control (descriptive exact two-sided binomial sign test)

| Control | Gains | Losses | Net | Discordances | p |
| --- | ---: | ---: | ---: | ---: | ---: |
| association | 5 | 0 | +5 | 5 | 0.0625 |
| wrong_country | 39 | 0 | +39 | 39 | 3.64e-12 |
| shuffled | 46 | 0 | +46 | 46 | 2.84e-14 |
| j19_s_only | 10 | 0 | +10 | 10 | 0.00195 |
| j19_primary | 7 | 0 | +7 | 7 | 0.0156 |

## Verdict

**PASSED** (all 7 predeclared criteria met).

- `primary >= 42/46`: True (`46/46`)
- `primary - association >= 3`: True (`+5`)
- `primary - wrong_country >= 3`: True (`+39`)
- `primary - shuffled >= 3`: True (`+46`)
- `primary - j19_s_only >= 3`: True (`+10`)
- `primary - j19_primary >= 3`: True (`+7`)
- `fixes >= 7/10 where J19 s_only was wrong`: True (`10/10`)

Changing the country changed 39 choices. A fixed city ranking cannot explain
this, though one country rotation cannot establish general binding. Only five
pairs distinguish the primary and association prompts (descriptive p = 0.0625).
The shuffled draw had 21 negative and 19 positive signs and reversed every
choice. Its direction can invert shared signal. One draw gives no estimate of
chance performance. This is a teacher probe on a reused benchmark.

## Leakage review

Read-only review of `tools/ro02_harvest/cues.py` and
`tools/ro02_harvest/embed_names.py`: **no leakage found**. Prompts are
identical templates containing no target roles or pair ordering; candidate
cities are sorted before manifest construction; prompts are sorted and unique
(516 total); each prompt is independently embedded with last-token pooling and
no decoding.

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.relation_cue --data-root .data
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_relation_cue.py
```
