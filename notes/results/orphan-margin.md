# J78-orphan-margin: Train-only mutual margin calibration against J77 false edges

**Result:** **FAIL** (`passed=false`). Calibrating a strict minimum mutual similarity margin strictly on the 80 training vectors (complete pool + 80 single deletions) yields `threshold = 0.003012`. On the J77 leave-one-out evaluation (92 deletions), this rejects **4 of the 5** J77 false edges (including the unaffected false edge `[8, 81]`), raising orphan refusal from 88/92 to 91/92, while keeping 34–36 true matches per trial. However, **1 false orphan edge (`[29, 41]` when deleting ID 81, Libya) survives**, so the zero-false-edges gate fails.

## Setup

- Script: `experiments/orphan_margin.py`
- Data: J20 association-only vectors (`relation-cue/pairs.npz`, `sha256: 3e66730716bf9fa239201d12103f5a08c0593af8d710d8b98828c30f0369c9b2`)
- Order: training seed `75` (80 vectors, 40 pairs); evaluation seed `76` (92 vectors, 46 pairs, identical to J76/J77)
- Score (per raw J76 reciprocal edge `(i, j)`, no rematching): `min(cos(i, j) - max_{k != i, j} cos(i, k), cos(j, i) - max_{k != i, j} cos(j, k))`
- Calibration (frozen before eval): 81 training matrices (complete 80-vector pool + all 80 single deletions); `threshold = max(false edge scores)` or `0.0` if none; accept iff `score > threshold` (strict equality rejected)
- Device: `NVIDIA GeForce RTX 3090`
- Machine-readable output: `notes/results/orphan-margin.json`

## Calibration (Train Only)

- Calibration matrices: 81 (1 complete + 80 single deletions)
- True edges seen: 1,663
- False edges seen: 83
- Max observed false edge score (frozen threshold): `0.0030120015144348145` (deleting ID 68, false edge `[13, 34]` between Norway and Japan)

## Gates

| Gate | Requirement | Observed | Pass |
| --- | --- | --- | --- |
| Full J76 edges reproduced | Exact match to J76 reciprocal set | 36/36 raw edges | Yes |
| Raw J77 pairings reproduced | Exact match before filtering | 92/92 trials | Yes |
| Zero false edges (all 92 trials) | 0 | 1 (orphan edge `[29, 41]`, deleting ID 81 Libya) | **No** |
| Minimum true matches | >= 30 / 45 every trial | 34 (min=34, median=34.0, max=36) | Yes |

## Complete Eval Pool (92 vectors)

| Metric | Value |
| --- | ---: |
| Raw J76 reciprocal edges | 36 (36 true, 0 false) |
| Accepted edges (`score > threshold`) | 35 (35 true, 0 false) |
| Rejected edges | 1 (`[21, 86]`) |
| Coverage (of 46) | 0.76087 |

## Leave-One-Out Coverage Tradeoff (92 trials)

| Metric | Margin Filter (J78) | Raw J77 | Control (frozen J76 drop-incident) |
| --- | ---: | ---: | ---: |
| Total true matches | 3,152 | 3,241 (-89) | 3,240 (-88) |
| Total false edges | 1 | 5 | 0 |
| Unaffected false edges | 0 | 1 | 0 |
| Orphans matched / refused | 1 / 91 | 4 / 88 | 0 / 92 |
| Min / median / max true matches | 34 / 34.0 / 36 | 35 / 35.0 / 36 | 35 / — / — |
| Min / max coverage (of 45) | 0.755556 / 0.8 | 0.777778 / 0.8 | 0.777778 / — |

## Remaining Failure (1 / 92 trials)

| Deleted ID | Country | Orphan ID | Orphan matched | False edge | True matches |
| ---: | --- | ---: | --- | --- | ---: |
| 81 | Libya | 41 | Yes | `[29, 41]` | 35 |

The other 4 J77 false edges (`[40, 69]` del 23, `[45, 73]` del 27, `[8, 81]` del 51, `[58, 85]` del 64) were all rejected without rematching.

## Limitations

- **Known J77:** This experiment was motivated directly by the 5 observed J77 false edges on the same evaluation pool.
- **Reduced coverage target vs J77:** The predeclared minimum true-match gate was lowered from `>= 34` (J77) to `>= 30` (J78) to allow abstention margin.
- **Repeated pool:** Evaluates single deletions on the fixed 92-vector J76/J77 pool rather than fresh held-out pools.
- **Privileged training membership:** Calibration uses ground-truth training country membership to label training false edges.
- **Shared country words:** Both vectors in each pair share the country name in the prompt text.
- **Teacher inference on eval questions:** Vectors come from pre-exported teacher representations of the evaluation prompts.
- **Curated two per country:** Every country has exactly two vectors in the complete pool.
- **No role scoring:** Only pairing accuracy and abstention are scored; capital/other role projection is not scored.
- **No general safety claims:** This negative result shows that a train-calibrated mutual margin alone does not eliminate all false mutual edges under single-vector deletion, and no general claim about abstention safety is made.
