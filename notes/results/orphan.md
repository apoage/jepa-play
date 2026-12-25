# J77-orphan: Does mutual matching refuse an orphan?

**Result:** **FAIL** (`passed=false`). Re-running the unchanged J76 reciprocal nearest-neighbor matcher after deleting a single evaluation vector produces **5 false edges** across 92 trials (**4 orphans matched**, **1 false edge among unaffected groups**).

## Setup

- Script: `experiments/orphan.py`
- Data: J20 association-only evaluation vectors (`relation-cue/pairs.npz`, `sha256: 3e66730716bf9fa239201d12103f5a08c0593af8d710d8b98828c30f0369c9b2`)
- Order: J76 evaluation permutation (`eval_seed=76`, 92 vectors across 46 country pairs)
- Matcher: unchanged `blind_eval.reciprocal_nn_match`, called from scratch on only the remaining `(91, d)` numeric matrix per deletion (no identity, labels, full-matrix comparison, or metadata during inference)
- Control: privileged frozen J76 reciprocal edges with any edge incident to the deleted vector dropped
- Device: `NVIDIA GeForce RTX 3090`
- Machine-readable output: `notes/results/orphan.json` (58,560 bytes)

## Gates

| Gate | Requirement | Observed | Pass |
| --- | --- | --- | --- |
| Full J76 edges reproduced | Exact match to J76 reciprocal set | 36/36 edges | Yes |
| Zero false edges (all 92 trials) | 0 | 5 (4 orphan, 1 unaffected) | **No** |
| All orphans refused | 0 matched / 92 | 4 matched / 88 refused | **No** |
| Minimum true matches | >= 34 / 45 every trial | 35 (min=35, median=35.0, max=36) | Yes |

## Summary vs. Frozen-Memory Control

| Metric | Reciprocal (91-row LOO) | Control (frozen J76 drop-incident) |
| --- | ---: | ---: |
| Total true matches (over 92 trials) | 3,241 | 3,240 |
| Total false edges | 5 | 0 |
| Unaffected false edges | 1 | 0 |
| Orphans matched / refused | 4 / 88 | 0 / 92 |
| Min / median / max true matches | 35 / 35.0 / 36 | 35 / — / — |
| Min / max coverage (of 45) | 0.777778 / 0.8 | 0.777778 / — |

## Counterexamples (5 / 92 trials)

| Deleted ID | Country | Orphan ID | Orphan matched | False edge(s) | True matches |
| ---: | --- | ---: | --- | --- | ---: |
| 23 | Switzerland | 69 | Yes | `[40, 69]` | 35 |
| 27 | Morocco | 73 | Yes | `[45, 73]` | 35 |
| 51 | Armenia | 18 | No | `[8, 81]` (unaffected) | 35 |
| 64 | Kazakhstan | 85 | Yes | `[58, 85]` | 35 |
| 81 | Libya | 41 | Yes | `[29, 41]` | 36 |

Note that deleting ID 51 (Armenia) did not cause its orphan (18) to match, but removing 51 altered mutual nearest-neighbor symmetry enough to create a new false edge `[8, 81]` between two unaffected vectors.

## Limitations

- **Repeated pool:** Tests single-vector deletions on the same fixed 92-vector evaluation pool used in J76 rather than fresh held-out pools.
- **Common country string:** Both vectors in each pair share the country name in the prompt text.
- **Teacher inference on eval questions:** Vectors come from pre-exported teacher representations of the evaluation prompts.
- **Curated two per country:** Every country has exactly two vectors in the complete pool, so orphan status is always a single leftover member of a curated pair.
- **No role scoring:** Only pairing accuracy and abstention are scored here; capital/other role projection is not scored.
- **No general safety claims:** This negative result shows that reciprocal nearest-neighbor matching alone does not guarantee safe abstention under even a single missing vector, and no general claim about abstention safety is made.
