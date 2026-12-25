# Can unordered teacher comparisons discover a shared city role beyond one labeled example?

Rung 3 (`J71-anonymous-axis`). We test whether fitting an unoriented axis from
40 unordered matched training pairs (with only a single labeled anchor to set
the sign) improves over that single labeled example alone on 46 disjoint
evaluation pairs where exact pair lookup cannot answer.

Seed: `71`, goal rule: `none`, deterministic, no planning. Strict ties count
as wrong in all arms. Device: `NVIDIA GeForce RTX 3090`.
Prompt export SHA256: `3e66730716bf9fa239201d12103f5a08c0593af8d710d8b98828c30f0369c9b2`.
Train/eval full entity names are disjoint (160 vs 211). Shared canonical
subwords: **7**. Exact labeled pair lookup coverage: **0/46**.

[Experiment](../../experiments/anonymous_axis.py) · [Scores](anonymous-axis.json)

## Method

No tuning. Reuses the cached J20 prompt embeddings (`relation-cue/pairs.npz`,
516 prompts total), manifest validation, and train/eval split. For each of the
40 matched training pairs, candidate cities are sorted by name and sides are
randomized independent of labels using `np.random.default_rng(71)`.

Let `X` be the `(40, D)` matrix of differences `v_left - v_right` of unit
prompt vectors (no further normalization or centering). We compute
`jnp.linalg.eigh(X @ X.T)`, take the top eigenvector, and set
`d = unit(X.T @ top_eigvec)`. Only after fitting do we orient the sign of `d`
using the lexicographically first training country (`Australia`: `Canberra` vs
`Sydney`). No other labels are used for `primary`.

- **primary**: capital prompt scored with anonymous capital axis (`top_eval=8.9445`, `flipped=False`, `anchor_margin=0.4435`).
- **neutral**: association prompt scored with its own anonymous association axis (`top_eval=0.5291`, `flipped=False`, `anchor_margin=0.0133`).
- **wrong_country**: wrong-country capital prompt (cyclic shift) scored with `primary` direction.
- **single_anchor**: single lex-first capital anchor difference direction `unit(v_Canberra - v_Sydney)` alone.
- **supervised**: J20 supervised capital mean direction fit on all 40 labeled training pairs.
- **exact_lookup**: exact `(country, {c0, c1})` pair lookup coverage from training (`0/46`).

Subgroups: **19** equal-token-count pairs, **27** unequal-token-count pairs.

## Results

| Arm | All / 46 | Equal tokens / 19 | Unequal tokens / 27 |
| --- | ---: | ---: | ---: |
| primary | 46 | 19 | 27 |
| neutral | 5 | 2 | 3 |
| wrong_country | 7 | 3 | 4 |
| single_anchor | 46 | 19 | 27 |
| supervised | 46 | 19 | 27 |

### Paired primary vs each control (descriptive exact two-sided binomial sign test)

| Control | Gains | Losses | Net | Discordances | p |
| --- | ---: | ---: | ---: | ---: | ---: |
| neutral | 41 | 0 | +41 | 41 | 9.09e-13 |
| wrong_country | 39 | 0 | +39 | 39 | 3.64e-12 |
| single_anchor | 0 | 0 | 0 | 0 | 1.0 |
| supervised | 0 | 0 | 0 | 0 | 1.0 |

Full per-pair predictions, candidate scores, and margins (`score(capital) - score(other)`) are recorded in [anonymous-axis.json](anonymous-axis.json).

## Verdict

**FAILED** (negative result: 4 of 5 predeclared criteria met).

- `primary >= 42/46`: True (`46/46`)
- `primary - neutral >= 3`: True (`+41`)
- `primary - wrong_country >= 3`: True (`+39`)
- `primary - single_anchor >= 1`: **False (`0`, 46 vs 46)**
- `primary - supervised >= -2`: True (`0`, 46 vs 46)

Although the anonymous capital axis achieves `46/46` with zero exact-lookup
coverage and strongly beats both the neutral anonymous axis (`+41`) and
wrong-country rotation (`+39`), the **single labeled anchor** direction
(`Australia`: `Canberra - Sydney`) alone already achieves `46/46`. Therefore
this benchmark cannot demonstrate that the 40 unordered comparisons improve
over one labeled example.

## Limitations and context

- **Explicit prompt prior**: both `primary` and `single_anchor` rely on the
  teacher's explicit capital question template (`Is {city} the capital of {country}?`).
- **Supplied pairs and one label**: the learner is given 40 matched country-city
  pairs (unordered) plus one labeled anchor (`Australia`: `Canberra` vs `Sydney`)
  for sign orientation.
- **Reused split**: this evaluates on the same J20/FRESH split (40 train, 46 eval)
  with 7 shared canonical subwords across train/eval names.
- **Offline extraction cost**: all 516 prompt vectors are cached offline from a
  previous offline extraction including evaluation questions. New questions would require new teacher vectors.
- **Narrow limits**: ceiling saturation (`46/46` for `primary`, `single_anchor`,
  and `supervised`) leaves no headroom to separate unordered axis discovery from
  a single labeled difference vector.

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.anonymous_axis --data-root .data
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_anonymous_axis.py tests/test_relation_cue.py
```
