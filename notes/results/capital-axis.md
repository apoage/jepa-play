# Can isolated name states distinguish capitals from other cities?

Rung 2 round 1 comparison on the 46 same-country city pairs from `FRESH` (40
training pairs, 46 evaluation pairs with an alternative). The original 40/55
groups are familiar throughout. A positive result is predictive status
evidence on this fixed list only. A country-independent score alone cannot demonstrate
country-specific knowledge.

Seed: `19`, goal rule: `none`, deterministic, no planning. Strict ties count
as wrong in all arms. Device: `NVIDIA GeForce RTX 3090`.
Context export SHA256: `ca17dbb4a480e8a27cc4daf7724d78d517e4d79579e1bc6d924ebfe4953c862e`.
Train/eval full entity names are disjoint (160 vs 211). Shared canonical
subwords: **7**.

[Experiment](../../experiments/capital_axis.py) · [Scores](capital-axis.json)

## Method

No tuning. City features exclude target roles. Candidate pairs are presented
in sorted order before scoring.

- `S(country, city)`: cosine of J15 uniform country and city vectors.
- `D`: unit vector of mean training `(ctx(capital) - ctx(other_city))` using
  J18 unit-normalized contextual rows centered on unique training names only.
- `T(city)`: `ctx(city) . D`.
- Training-only equal-scale normalization divides each score by the RMS of its
  training pair differences (floor `1e-8`):
  - `scale_S`: `0.085662`
  - `scale_T`: `0.419421`
  - `scale_shuffled`: `0.360002`
- **primary**: `S / scale_S + T / scale_T`
- Controls:
  - **s_only**: `S` alone (baseline check: `36/46`).
  - **t_only**: `T` alone.
  - **shorter**: shorter canonical token count, shorter Unicode spelling as
    tiebreaker.
  - **shuffled**: `S / scale_S + T_shuf / scale_shuf` using
    `np.random.default_rng(19).choice([-1, 1], size=40)` multiplying training
    differences before averaging.

Subgroups: **19** equal-token-count pairs, **27** unequal-token-count pairs.

## Results

| Arm | All / 46 | Equal tokens / 19 | Unequal tokens / 27 |
| --- | ---: | ---: | ---: |
| primary | 39 | 15 | 24 |
| s_only | 36 | 13 | 23 |
| t_only | 30 | 14 | 16 |
| shorter | 28 | 6 | 22 |
| shuffled | 35 | 14 | 21 |

### Paired primary vs each control (descriptive exact two-sided binomial sign test)

| Control | Split | Gains | Losses | Net | Discordances | p |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| s_only | all | 6 | 3 | +3 | 9 | 0.5078 |
| t_only | all | 9 | 0 | +9 | 9 | 0.0039 |
| shorter | all | 14 | 3 | +11 | 17 | 0.0127 |
| shuffled | all | 5 | 1 | +4 | 6 | 0.2188 |
| s_only | equal tokens | 4 | 2 | +2 | 6 | 0.6875 |

## Verdict

**FAILED** (`primary >= 41/46` missed at `39/46`).

- `primary >= 41/46`: **False** (`39/46`)
- `primary - s_only >= 3`: True (`+3`)
- `primary - t_only >= 3`: True (`+9`)
- `primary - shorter >= 3`: True (`+11`)
- `primary - shuffled >= 3`: True (`+4`)
- `primary - s_only >= 2` on equal-token-count pairs: True (`+2`)

The training-only capital-status direction adds `+3` net wins over `s_only`
(`6` gains, `3` losses, `p = 0.5078`), `+4` over `shuffled`, `+9` over
`t_only`, and `+11` over `shorter`, and `+2` over `s_only` on the 19
equal-token-count pairs, but falls 2 short of the predeclared `41/46` bar.
No claim beyond these 46 fixed cases.

## Reproduction

Use the [J18 offline export](name-context.md#reproduction) and J15 static rows.

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.capital_axis --data-root .data
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_capital_axis.py
```

The independent GPU rerun reproduced all picks, counts and decisions. The
largest difference in a saved score was 1.74 × 10⁻⁷. The archive uses the
lead's rerun. Seeded inputs do not guarantee byte-identical GPU reductions.
