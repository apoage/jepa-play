# Pair-control probe (J74-pair-control)

## Goal

R3 attribution test: J73's pooled association-only anonymous axis scored **1568 / 1840** versus **1340 / 1840** for the single-anchor baseline. Does matching the two candidate vectors from the **same country** during anonymous axis fitting improve over regrouping the exact same 80 association vectors?

## Setup and config

- Script: `experiments/pair_control.py`
- Results JSON: `notes/results/pair-control.json` (90,580 bytes, compact; under 1 MB)
- Seed: `71` (reuses J71 unordered training sides), `goal_rule: none`, `deterministic: true`, `planning: false`
- Cue: `association_only` (172 association prompts total; no capital cue vectors passed)
- Cache SHA-256: `3e66730716bf9fa239201d12103f5a08c0593af8d710d8b98828c30f0369c9b2` (matches J73)
- Device: `NVIDIA GeForce RTX 3090`
- Protocol: Keep the 40 left association vectors fixed; rotate the 40 right association vectors by every cyclic shift `0..39` on the same order. Shift `0` reproduces J73 (40/40 matched country pairs). Shifts `1..39` break every country pairing (0/40 matched country pairs). For each shift, fit an unoriented anonymous axis per J73, then independently orient it with each **original** labeled association anchor, and score the same 46 eval pairs (strict ties fail).

## Results

| Metric | Value |
| --- | --- |
| Shift 0 (matched, J73 reproduction) | **1568 / 1840** |
| Broken shifts (1..39) count | 39 |
| Broken shifts range (min – max) | 1064 – 1532 |
| Broken shifts mean | 1330.46 |
| Broken shifts median | 1316.0 |
| Shift 0 minus broken mean | **+237.54** |
| Shift 0 strictly beats / ties / loses | **39 / 0 / 0** |
| J73 single-anchor baseline | 1340 / 1840 |
| Shift 0 minus J73 single | +228 |
| Broken mean minus J73 single | -9.54 |
| Broken shifts above / tied / below J73 single | 18 / 0 / 21 |

## Predeclared gates (PASS)

| Gate | Threshold | Observed | Result |
| --- | --- | --- | --- |
| Matches J73 primary picks identically | exact match | exact match | PASS |
| Exceeds mean of 39 broken totals | >= +80 | +237.54 | PASS |
| Strictly beats broken shifts | >= 36 / 39 | 39 / 39 | PASS |

No independence or p-value claims are made: the 39 cyclic shifts reuse the same 80 training vectors, the same 40 orientation anchors, and the same 46 evaluation pairs.

## Limitations and discussion

- **Known primary**: J73's pooled total (1568/1840) was already known before running this control.
- **Reused split**: This evaluates on the same J20 40-train / 46-eval split used by J71–J73.
- **Supplied pairs**: Both training and evaluation provide pre-paired candidate sets rather than open-ended retrieval or generation.
- **Teacher inference on eval questions**: The underlying association vectors come from frozen teacher inference on the evaluation prompts.
- **Shared subwords**: Full entity names are disjoint between train and eval, but subword pieces may still overlap.
- **Salience confound**: A pooled axis difference can still reflect general city/entity salience or frequency rather than a relational capital signal.
- **Order sensitivity**: Cyclic shifts preserve the relative order of the right list across the original fixed country order with seed-71 side assignments; other permutations or non-cyclic regroupings are not covered here.
- **Training grouping only**: This probe tests only whether within-country pairing of the 80 training vectors matters when fitting the anonymous axis. Because orientation still uses each original labeled anchor and evaluation still scores supplied pairs, it **cannot establish country binding**.
