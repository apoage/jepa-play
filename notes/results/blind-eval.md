# Blind-eval probe (J76-blind-eval)

## Goal

R3/R4 test: can the frozen J75 greedy training axis (seed 75) and its 40 individual original anchor orientations carry over to anonymous evaluation vectors, and can reciprocal unique nearest-neighbor matching avoid false pairings by abstaining on uncertain matches?

## Setup and config

- Script: `experiments/blind_eval.py`
- Results JSON: `notes/results/blind-eval.json` (compact, 28,833 bytes; under 1 MB; no raw vectors, weights, or local absolute paths)
- Training seed: `75` (frozen J75 greedy training pairing and unoriented axis; 40 individual original anchor orientations)
- Evaluation seed: `76` (`numpy.random.default_rng(76).permutation()` of the lexicographically sorted 92 evaluation association prompts)
- `goal_rule`: `none`, `deterministic`: `true`, `planning`: `false`
- Cue: `association_only` (172 association prompts total; no capital cue vectors passed)
- Cache SHA-256: `3e66730716bf9fa239201d12103f5a08c0593af8d710d8b98828c30f0369c9b2` (matches J75)
- Device: `NVIDIA GeForce RTX 3090`
- Matchers (receive ONLY the `(92, d)` numeric matrix — no metadata, labels, or side info):
  - **Greedy**: J75 greedy max-cosine matching (all 46 edges).
  - **Reciprocal**: reciprocal unique highest-cosine neighbor edges only (no rematching; ties abstain; remaining vectors are GAP).
  - **Random adjacent**: adjacent pairs `(0, 1), (2, 3), ..., (90, 91)` on the identical shuffle.
- Scoring: each accepted edge is scored by each of the 40 frozen directed projections (strict ties fail). A joint hit requires **both** a true same-country pair **and** the capital chosen. Wrong pairs receive zero even if a capital wins.

## Results

| Arm | Accepted edges | True pairs | False edges | GAP vectors | Pairing precision | Coverage | Joint hits (/ 1840) | Cond. accuracy | Per-anchor (min / med / max) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `greedy` | 46 | 40 | 6 | 0 | 0.869565 | 0.869565 | 1310 | 0.711957 | 5 / 35.0 / 35 |
| `reciprocal` | 36 | 36 | 0 | 20 | **1.000000** | 0.782609 | **1162** | **0.806944** | 5 / 31.0 / 31 |
| `random_adjacent` | 46 | 1 | 45 | 0 | 0.021739 | 0.021739 | 37 | 0.020109 | 0 / 1.0 / 1 |

Comparisons:
- J75 supplied eval reference: `1532 / 1840`
- `reciprocal` minus `random_adjacent`: **+1125**
- `reciprocal` minus `greedy`: **-148** (trading 10 fewer accepted edges / 4 fewer true pairs for **0** false edges and +0.095 conditional accuracy)
- `reciprocal` minus J75 supplied eval: **-370**
- `greedy` minus J75 supplied eval: **-222**
- `greedy` minus `random_adjacent`: **+1273**

## Predeclared gates (PASS)

| Gate (reciprocal arm) | Threshold | Observed | Result |
| --- | --- | --- | --- |
| Recovered true pairs | `>= 30 / 46` | `36 / 46` | PASS |
| False edges | `== 0` | `0` | PASS |
| Joint hits | `>= 960 / 1840` | `1162 / 1840` | PASS |
| Beats `random_adjacent` | `>= +800` | `+1125` | PASS |

No tuning was performed.

## Discussion and limitations

- **Grouping mistakes vs role mistakes (no general safety claim)**: Reciprocal matching eliminates *grouping* mistakes on this dataset (0 false edges, 20 vectors left as GAP) while preserving 36/46 true pairs, raising conditional accuracy on accepted edges from 0.712 (`greedy`) to 0.807 (`reciprocal`). It does **not** eliminate *role* mistakes: within accepted true pairs, the directed projection still misclassifies capitals on ~19.3% of `(anchor, edge)` observations (and the worst individual anchor drops to 5/36). Abstaining on uncertain pairs is a dataset-specific precision/coverage trade-off, not a general safety guarantee.
- **Common country word in teacher prompts**: Each same-country pair shares the literal country name string in its teacher prompt, giving cosine similarity a direct surface cue for clustering same-country vectors.
- **Reused split**: This evaluates on the same J20 40-train / 46-eval split used by J71–J75.
- **Curated two per country**: The evaluation pool contains exactly two curated cities per country rather than open-ended candidates or distractors of varying counts.
- **One orientation label**: Each evaluation row still uses one original labeled association anchor to orient the unoriented J75 axis.
- **Teacher inference on eval questions**: All vectors come from frozen teacher inference on the evaluation prompts.
- **Shared subwords**: Full entity names are disjoint between train and eval, but subword pieces may overlap.
- **Cannot establish country binding**: Recovering same-country pairs in teacher association embeddings and scoring capitals does not establish that the representation binds a city to its specific country.
