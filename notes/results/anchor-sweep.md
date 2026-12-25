# Does unordered fitting improve expected accuracy over a random training anchor?

Rung 3 round 2 (`J72-anchor-sweep`). In `J71-anonymous-axis`, the single
lexicographically first anchor (`Australia`) saturated at `46/46` for both the
anonymous capital axis and the single-anchor direction. Here we evaluate a
uniform choice over all 40 training anchors with no selection.

Seed: `71`, goal rule: `none`, deterministic, no planning. Strict ties count
as wrong in all arms. Device: `NVIDIA GeForce RTX 3090`.
Prompt export SHA256: `3e66730716bf9fa239201d12103f5a08c0593af8d710d8b98828c30f0369c9b2`.
Train/eval full entity names are disjoint (160 vs 211). Shared canonical
subwords: **7**. Exact labeled pair lookup coverage: **0/46**.

[Experiment](../../experiments/anchor_sweep.py) · [Scores](anchor-sweep.json)

## Method

No tuning. Reuses the cached J20 prompt embeddings (`relation-cue/pairs.npz`,
516 prompts total), manifest validation, and train/eval split. Unoriented
capital and neutral axes are fit **once** on the 40 anonymous training pairs
using J71's seed `71` unordered construction and `jnp.linalg.eigh(X @ X.T)`
(`capital_top_eigenvalue=8.9445`, `neutral_top_eigenvalue=0.5291`).

For each of the 40 training countries independently:
- **primary**: orient the unoriented capital axis using only that country's
  labeled capital pair (zero projection => zero vector => ties).
- **single_anchor**: unit difference direction from that country's labeled
  capital pair alone.
- **neutral**: orient the unoriented neutral association axis using only that
  country's labeled association pair.
- **wrong_country**: wrong-country capital prompt (cyclic shift) scored with
  that anchor's oriented `primary` axis.

All 46 disjoint J20 eval pairs are scored per anchor (`40 x 46 = 1840`
anchor-eval observations per arm; strict ties fail).

## Results

| Arm | Total / 1840 | Min / 46 | Median / 46 | Max / 46 |
| --- | ---: | ---: | ---: | ---: |
| primary | 1840 | 46 | 46.0 | 46 |
| single_anchor | 1840 | 46 | 46.0 | 46 |
| neutral | 1568 | 5 | 41.0 | 41 |
| wrong_country | 280 | 7 | 7.0 | 7 |

### Paired primary vs each control (across 1840 anchor-eval observations)

| Control | Gains | Losses | Net | Anchors improving / tied / regressing |
| --- | ---: | ---: | ---: | ---: |
| single_anchor | 0 | 0 | 0 | 0 / 40 / 0 |
| neutral | 272 | 0 | +272 | 40 / 0 / 0 |
| wrong_country | 1560 | 0 | +1560 | 40 / 0 / 0 |

### Sign consistency across 40 anchors

| Axis | Kept | Flipped | Zero projection |
| --- | ---: | ---: | ---: |
| capital (`primary`) | 40 | 0 | 0 |
| neutral (`association`) | 2 | 38 | 0 |

### Australia reproduces J71

`Australia` (`Canberra` vs `Sydney`) matches J71 exactly:
- `capital_flipped=False`, `capital_anchor_margin=0.443513`
- `neutral_flipped=False`, `neutral_anchor_margin=0.013255`
- Totals: `primary=46`, `single_anchor=46`, `neutral=5`, `wrong_country=7`

Full per-anchor per-eval picks and margins are stored compactly in
[anchor-sweep.json](anchor-sweep.json) (106 KB).

## Verdict

**FAILED** (negative result: 3 of 4 predeclared criteria met).

- `primary >= 1680/1840`: True (`1840/1840`)
- `primary - single_anchor >= 40`: **False (`0`, 1840 vs 1840)**
- `primary - neutral >= 120`: True (`+272`)
- `primary - wrong_country >= 120`: True (`+1560`)

Every single one of the 40 individual training anchors alone achieves `46/46`
on this benchmark. Uniform anchor selection therefore still leaves zero headroom
to distinguish unordered axis fitting from a single labeled example.

## Limitations and context

- **No pseudoreplication claims**: the `40 x 46 = 1840` anchor-eval
  observations are not 1840 independent samples; they share the same 46 eval
  pairs and the same two unoriented axes fit once on the 40 training pairs.
- **Exact lookup has no coverage**: `(country, {c0, c1})` exact pair lookup
  covers `0/46` eval pairs.
- **Supplied pairs and capital cue**: both `primary` and `single_anchor` rely
  on supplied matched country-city pairs and the teacher's explicit capital
  question template (`Is {city} the capital of {country}?`).
- **Cached evaluation teacher inference**: all 516 prompt vectors come from a
  previous offline extraction that includes evaluation questions; new questions
  would require new teacher inference.
- **Subsplit reuse and shared subwords**: this reuses the J20 split (40 train,
  46 eval) with 7 shared canonical subwords across train and eval names.

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.anchor_sweep --data-root .data
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_anchor_sweep.py tests/test_anonymous_axis.py
```
