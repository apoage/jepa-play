# J79-role-veto: Anonymous role-axis sign veto on J78 margin-filtered matches

**Verdict: FAIL (negative result — coverage collapse).** The frozen anonymous
role-axis sign veto eliminated the remaining J78 false edge (0 vs 1) and
refused all 92 orphans, but collapsed true matches from 3152 to 720 across the
92 leave-one-out deletion trials (min 7, median 8.0, max 8 per trial vs the
predeclared gate of >= 30).

## Protocol

- Cache: J20 `relation-cue/pairs.npz` (`sha256: 3e66730716bf9fa239201d12103f5a08c0593af8d710d8b98828c30f0369c9b2`), association vectors only.
- Disjoint full entity names between train (40 pairs / 80 vectors) and eval (46 pairs / 92 vectors).
- Frozen BEFORE eval on train seed 75:
  - J78 strict mutual margin threshold: `0.0030120015144348145` (`score > threshold`, equality rejected).
  - J75 greedy anonymous unoriented axis (no sign orientation, no role labels; top eigenvalue `0.5121215581893921`).
  - Projection center: median of the 80 training projections (`-0.11057769507169724`; 40 positive, 40 negative, 0 zero after centering).
- Inference (eval seed 76): independent matching on each of 92 live `(91, d)` matrices after one deletion; no metadata, missing rows, labels, or full memory.
- Veto rule: keep edge `(i, j)` iff centered projections `p_i` and `p_j` have strictly opposite signs (`(p_i > 0 and p_j < 0) or (p_i < 0 and p_j > 0)`). Zero rejected. No rematching.
- No tuning. `goal_rule: none`, `deterministic: true`, `planning: false`.

## Results

| Arm / metric | True matches | False edges | Orphans matched | Orphans refused | Min / Med / Max true per trial |
| --- | ---: | ---: | ---: | ---: | --- |
| Raw J77 (reciprocal NN) | 3241 | 5 | — | — | — |
| J78 (margin filter) | 3152 | 1 | — | — | — |
| **J79 primary (J78 + role veto)** | **720** | **0** | **0** | **92** | **7 / 8.0 / 8** |
| J79 secondary (sign-only on raw J77) | 720 | 1 | 0 | 92 | 7 / 8.0 / 8 |

- Coverage tradeoff vs J78: `-2432` true matches (`min_coverage = 0.155556`, `max_coverage = 0.177778` out of 45 remaining pairs), for `-1` false edge.
- Coverage tradeoff vs raw J77: `-2521` true matches, for `-5` false edges.
- Complete 92-vector eval pool:
  - Raw J76 reciprocal edges: `36`
  - J78 accepted: `35` true, `0` false
  - J79 primary accepted: `8` true, `0` false (`27` vetoed, coverage `0.173913`)
  - J79 sign-only on raw J76: `8` true, `0` false (`28` vetoed)

## Predeclared Gates

- `full_j76_edges_reproduced`: `True`
- `raw_j77_edges_reproduced`: `True`
- `j78_edges_reproduced`: `True`
- `zero_false_edges_all_trials`: `True`
- `min_true_matches_at_least_30`: `False` (min = 7 across 92 failing trials)
- Overall `passed`: `False`

## Limitations & Context

- **Known J77/J78 baseline:** J77 already showed 5 false edges over 92 deletions; J78 reduced that to 1 false edge while keeping 3152 true matches.
- **Repeated pool:** All 92 deletion trials draw from the same single 92-vector evaluation pool, so trials are highly correlated.
- **Privileged training membership for margin calibration:** The J78 threshold uses training country membership to identify false edges during calibration.
- **Shared country words:** Prompts in each pair share the country name string.
- **Teacher inference on eval questions:** Cached vectors come from teacher inference on the eval questions.
- **Curated two per country:** Every country has exactly two vectors in the complete pool, which is cleaner than open-world retrieval.
- **No general safety claims:** Neither this veto nor the J78 margin filter establishes general safety beyond this small curated probe.
- **Why coverage collapsed:** The unoriented axis from J75 greedy pairing centered at the training median placed only 8 of 35 true J78 edges on strictly opposite sides of the center in the complete eval pool (and 7–8 per deletion trial). This probe does not establish why.

## Artifacts

- Script: `experiments/role_veto.py`
- Tests: `tests/test_role_veto.py`
- Data: `notes/results/role-veto.json` (`151898` bytes)
