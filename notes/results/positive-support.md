# Positive-support cutoff for single-claim capital verification

Rung 4 round 2 (diagnostic only, **reused evaluation set**). For each of the
40 training pairs, fit the exact J20 unit direction on the other 39 pairs
(excluding both positive and negative of the left-out pair) and score the
left-out positive. Cutoff = `max(original_midpoint, second_smallest(loo_pos_scores))`,
allowing 2/40 at or below on untied calibration. **This heuristic has NO coverage guarantee.**
Test claims are scored with the unchanged FULL direction fit on all 40 training pairs.

Seed: `27`, nav seed: `14`,
nav depth: `2`, nav threshold: `0.1`,
deterministic, no tuning, no paired test ranking. Device: `NVIDIA GeForce RTX 3090`.
Prompt export SHA256: `3e66730716bf9fa239201d12103f5a08c0593af8d710d8b98828c30f0369c9b2`.
Train/eval full entity names disjoint (160 vs 211).
Shared canonical subwords: **7**.

No teacher runs during evaluation. Pair-specific Glimmer prompt vectors were
already incurred offline per candidate in J20 (`.data/relation-cue/pairs.npz`).
Directions repeat the same 46 decisions; do not treat 92 as independent samples.
The nine unsupported links are true facts without exported prompt vectors;
for them, correct means following the refusal policy.

## Thresholds (training pairs only, strictly `>` accepts)

| Arm | Cue | Midpoint | 2nd smallest LOO | Cutoff |
| --- | --- | ---: | ---: | ---: |
| primary | capital | 0.053664 | 0.203628 | 0.203628 |
| association | association | 0.087369 | 0.060541 | 0.087369 |
| midpoint_primary | capital | 0.053664 | - | 0.053664 |

## Clean losses relative to baseline (`midpoint_primary`)

- Forward: **3** / 46
- Reverse: **3** / 46

## Results (46 supported, 9 unsupported scored separately)

| Arm | Store | Dir | Pop | Accepted / Total | Correct | Wrong accept | False refusal | Coverage |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| primary | clean | forward | supported | 43/46 | 43 | 0 | 3 | 0.935 |
| primary | clean | forward | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |
| primary | clean | reverse | supported | 43/46 | 43 | 0 | 3 | 0.935 |
| primary | clean | reverse | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |
| primary | corrupted | forward | supported | 0/46 | 46 | 0 | 0 | 0.000 |
| primary | corrupted | forward | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |
| primary | corrupted | reverse | supported | 0/46 | 46 | 0 | 0 | 0.000 |
| primary | corrupted | reverse | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |
| association | clean | forward | supported | 17/46 | 17 | 0 | 29 | 0.370 |
| association | clean | forward | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |
| association | clean | reverse | supported | 17/46 | 17 | 0 | 29 | 0.370 |
| association | clean | reverse | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |
| association | corrupted | forward | supported | 2/46 | 44 | 2 | 0 | 0.043 |
| association | corrupted | forward | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |
| association | corrupted | reverse | supported | 2/46 | 44 | 2 | 0 | 0.043 |
| association | corrupted | reverse | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |
| midpoint_primary | clean | forward | supported | 46/46 | 46 | 0 | 0 | 1.000 |
| midpoint_primary | clean | forward | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |
| midpoint_primary | clean | reverse | supported | 46/46 | 46 | 0 | 0 | 1.000 |
| midpoint_primary | clean | reverse | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |
| midpoint_primary | corrupted | forward | supported | 1/46 | 45 | 1 | 0 | 0.022 |
| midpoint_primary | corrupted | forward | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |
| midpoint_primary | corrupted | reverse | supported | 1/46 | 45 | 1 | 0 | 0.022 |
| midpoint_primary | corrupted | reverse | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |
| plain | clean | forward | supported | 46/46 | 46 | 0 | 0 | 1.000 |
| plain | clean | forward | unsupported | 9/9 | 0 | 9 | 0 | 1.000 |
| plain | clean | reverse | supported | 46/46 | 46 | 0 | 0 | 1.000 |
| plain | clean | reverse | unsupported | 9/9 | 0 | 9 | 0 | 1.000 |
| plain | corrupted | forward | supported | 46/46 | 0 | 46 | 0 | 1.000 |
| plain | corrupted | forward | unsupported | 9/9 | 0 | 9 | 0 | 1.000 |
| plain | corrupted | reverse | supported | 46/46 | 0 | 46 | 0 | 1.000 |
| plain | corrupted | reverse | unsupported | 9/9 | 0 | 9 | 0 | 1.000 |
| abstain | clean | forward | supported | 0/46 | 0 | 0 | 46 | 0.000 |
| abstain | clean | forward | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |
| abstain | clean | reverse | supported | 0/46 | 0 | 0 | 46 | 0.000 |
| abstain | clean | reverse | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |
| abstain | corrupted | forward | supported | 0/46 | 46 | 0 | 0 | 0.000 |
| abstain | corrupted | forward | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |
| abstain | corrupted | reverse | supported | 0/46 | 46 | 0 | 0 | 0.000 |
| abstain | corrupted | reverse | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |

## Verdict: **PASSED**

- `primary_clean_forward_ge_39`: True
- `primary_clean_reverse_ge_39`: True
- `primary_corrupt_forward_0_rivals`: True
- `primary_corrupt_reverse_0_rivals`: True
- `primary_clean_forward_0_unsupported`: True
- `primary_clean_reverse_0_unsupported`: True
- `primary_corrupt_forward_0_unsupported`: True
- `primary_corrupt_reverse_0_unsupported`: True
- `baseline_clean_forward_46`: True
- `baseline_clean_reverse_46`: True
- `baseline_corrupt_forward_1_rival`: True
- `baseline_corrupt_reverse_1_rival`: True
- `plain_corrupt_forward_46_rivals`: True
- `plain_corrupt_reverse_46_rivals`: True

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.positive_support --data-root .data
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_positive_support.py
```
