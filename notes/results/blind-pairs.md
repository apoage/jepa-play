# Blind-pairs probe (J75-blind-pairs)

## Goal

R3 attribution test: remove the supplied training pairing from J74. When all 80 unit association training vectors are shuffled together and a matcher receives only the `(80, d)` numeric matrix (no names, labels, indices, or side info), can greedy maximum-cosine pairing recover same-country groups and recover most of J73's pooled gain?

## Setup and config

- Script: `experiments/blind_pairs.py`
- Results JSON: `notes/results/blind-pairs.json` (compact; under 1 MB; no raw vectors, weights, or local absolute paths)
- Seed: `75` (`numpy.random.default_rng(75).permutation()` of the lexicographically sorted 80-prompt list)
- `goal_rule`: `none`, `deterministic`: `true`, `planning`: `false`
- Cue: `association_only` (172 association prompts total; no capital cue vectors passed)
- Cache SHA-256: `3e66730716bf9fa239201d12103f5a08c0593af8d710d8b98828c30f0369c9b2` (matches J73 and J74)
- Device: `NVIDIA GeForce RTX 3090`
- Protocol:
  - **Greedy matcher**: JAX Gram matrix on unit-normalized rows; greedily select highest-cosine unused edge `(i, j)` with `i < j` until perfect matching (40 pairs). Ties broken lexicographically by shuffled positions `(i, j)`.
  - **Control (`random_adjacent`)**: Adjacent pairs `(0, 1), (2, 3), ..., (78, 79)` on the identical shuffle.
  - Fit the J72 unoriented anonymous axis (`anchor_sweep.fit_unoriented_axis`) on each matching **before** revealing any anchor.
  - Independently orient with each original labeled association anchor (`anchor_sweep.orient_axis`), then score the supplied 46 J20 eval pairs per J73 (strict ties fail).

## Results

| Metric | Value |
| --- | --- |
| Exact training groups recovered (greedy) | **35 / 40** |
| Exact training groups recovered (random_adjacent) | 0 / 40 |
| Greedy total | **1532 / 1840** (min 5, median 41.0, max 41) |
| Random adjacent total | 1362 / 1840 (min 6, median 40.0, max 40) |
| J73 supplied (paired) reference | 1568 / 1840 |
| J73 single-anchor reference | 1340 / 1840 |
| J74 broken shifts mean reference | 1330.46 |
| Greedy minus random_adjacent | **+170** |
| Greedy minus J73 single | **+192** |
| Greedy minus J74 broken mean | **+201.54** |
| Greedy minus J73 supplied | -36 |
| Exact lookup coverage | 0 / 46 |
| Unoriented top eigenvalue (greedy / random) | 0.512121 / 0.724753 |
| Sign consistency (greedy: kept / flipped / zero) | 3 / 37 / 0 |
| Sign consistency (random: kept / flipped / zero) | 33 / 7 / 0 |

## Predeclared gates (PASS)

| Gate | Threshold | Observed | Result |
| --- | --- | --- | --- |
| Recovered exact training groups | `>= 20 / 40` | `35 / 40` | PASS |
| Greedy total | `>= 1488 / 1840` | `1532 / 1840` | PASS |
| Greedy minus random_adjacent | `>= +80` | `+170` | PASS |
| Greedy minus J73 single (1340) | `>= +80` | `+192` | PASS |

No tuning was performed.

## Limitations and discussion

- **Shared country string in teacher prompts**: Each same-country pair shares the literal country name string in its teacher prompt, giving cosine similarity a direct surface cue for clustering vectors from the same country.
- **Salience confound**: A pooled axis difference can still reflect general city/entity salience or frequency rather than a relational capital signal.
- **Known two-per-country prior**: The perfect-matching procedure assumes every vector belongs to a pair of size exactly 2.
- **One orientation label**: Each evaluation row still uses one original labeled association anchor to orient the unoriented axis.
- **Reused split**: This evaluates on the same J20 40-train / 46-eval split used by J71–J74.
- **Supplied evaluation pairs**: Evaluation still scores pre-paired candidate sets rather than open-ended retrieval or generation.
- **Teacher inference on eval questions**: All vectors come from frozen teacher inference on the evaluation prompts.
- **Shared subwords**: Full entity names are disjoint between train and eval, but subword pieces may still overlap.
- **Cannot establish country binding**: Recovering same-country pairs in teacher association embeddings and scoring supplied pairs does not establish that the representation binds a city to its specific country.
