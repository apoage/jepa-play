# Can isolated contextual name vectors recover multi-piece composition?

Rung 1 round 3 comparison against [J15's uniform average](multitoken.md) on the
same previously seen 40 training triples, 55 evaluation groups, and 156
candidates. Higher offline cost than the static table: each unique canonical
name was passed once through the pinned Q4_K Glimmer on RO02 as
`"Name: <canonical name>\n"` with last-token pooling and no facts, labels,
demonstrations, grouping, or target-role clues. No claim of static extraction
or generalization beyond these 55 previously seen groups.

Seed: `18`, gain: `0.5`, deterministic, no planning. Strict ties count as
wrong. Device: `NVIDIA GeForce RTX 3090`.
Context export SHA256: `ca17dbb4a480e8a27cc4daf7724d78d517e4d79579e1bc6d924ebfe4953c862e`.
Dimensions: static `6656`, context `6656`.

[Experiment](../../experiments/name_context.py) · [Scores](name-context.json)

## Method

No tuning and no candidate, role, or label access are used in composition.

1. Unit-normalize each contextual row from `.data/name-context/names.npz`.
2. Subtract the mean of unit-normalized contextual rows of unique training names
   only (160 names, including training distractors).
3. Unit-normalize each centered contextual row again.

Arms:

- **uniform**: existing J15 canonical uniform unit average (`multitoken.pool(..., multi=False)`).
- **context**: centered contextual unit vector alone.
- **combined**: concatenate J15 canonical uniform unit vector with centered
  contextual unit vector and divide by `sqrt(2)`.
- **permuted**: same concatenation with contextual rows randomly permuted within
  each split independently via one `np.random.default_rng(18)` applied to
  sorted training names (160) then sorted evaluation names (211).

Train and evaluation full entity names are disjoint (160 vs 211; 371 total).
**7** canonical subword token IDs are shared between train and evaluation names.

## Results (routed scoring)

| Arm | Multi-piece capitals / 33 | Single-piece capitals / 22 | Adjectives / 55 | Both / 55 | Type / 156 |
| --- | ---: | ---: | ---: | ---: | ---: |
| uniform | 5 | 20 | 46 | 24 | 116 |
| context | 4 | 2 | 2 | 0 | 153 |
| combined | 4 | 3 | 35 | 5 | 153 |
| permuted | 1 | 1 | 2 | 1 | 94 |

### Paired vs uniform (descriptive exact two-sided binomial sign test)

| Arm | Split | Gains | Losses | Discordances | p |
| --- | --- | ---: | ---: | ---: | ---: |
| context | capital_multiple | 4 | 5 | 9 | 1.000 |
| context | capital_single | 1 | 19 | 20 | 4.01e-05 |
| context | capital_all | 5 | 24 | 29 | 5.46e-04 |
| context | adjective_all | 0 | 44 | 44 | 1.14e-13 |
| combined | capital_multiple | 4 | 5 | 9 | 1.000 |
| combined | capital_single | 1 | 18 | 19 | 7.63e-05 |
| combined | capital_all | 5 | 23 | 28 | 9.12e-04 |
| combined | adjective_all | 0 | 11 | 11 | 9.77e-04 |
| permuted | capital_multiple | 0 | 4 | 4 | 0.125 |
| permuted | capital_single | 0 | 19 | 19 | 3.81e-06 |
| permuted | capital_all | 0 | 23 | 23 | 2.38e-07 |
| permuted | adjective_all | 0 | 44 | 44 | 1.14e-13 |

## Verdict

**FAILED three of four gates.**

- `capital_multiple >= 9/33`: False (4/33)
- `capital_multiple - permuted >= 2`: True (4 - 1 = 3)
- `capital_single >= 19/22`: False (3/22)
- `adjective >= 44/55`: False (35/55)

Isolated contextual vectors strongly improve entity type separation
(`116/156` -> `153/156` for both `context` and `combined`), and `combined`
beats `permuted` on multi-piece capitals (`4` vs `1`), but fails to improve
multi-piece capitals over `uniform` (`5/33` -> `4/33`, 4 gains / 5 losses) and
severely degrades single-piece capitals (`20/22` -> `3/22`) and adjectives
(`46/55` -> `35/55`). No claim beyond these 55 previously seen groups.

## Reproduction

Start from [the J15 exports](multitoken.md#reproduction). The first name was
repeated as an order check and its cosine was one to FP32 precision. Stage only
the two scripts and sorted names during RO02 off hours. Use the verified GPU
UUID. Skip export if the local contextual rows already exist.

```bash
stage=$(mktemp -d)
cp tools/ro02_harvest/{embed_names.py,run.sh} "$stage/"
jq 'keys' .data/glimmer-tokens/pieces.json > "$stage/names.json"
orch-ro02 jepa-play "$stage" -o "$PWD/.data/name-context" -- "bash run.sh ${GPU_UUID:?} names"
```

With the teacher offline, run the scoring and tests from the repo root.

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.name_context --data-root .data
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_name_context.py
```
