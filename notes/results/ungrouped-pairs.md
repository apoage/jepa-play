# J96 Ungrouped Pairs

Can anonymous directed spelling pairs recover their opaque hub action without the two supplied bag labels?

## Setup
- J91 seeds: `23/25/31`, shuffle seed: `96`
- Startup local probes: `240` (bag sizes `[40, 40]`)
- Hub actions: `[1, 2]` (leaf inverses `[0, 3]`)
- Local mean LCP: low action `2` = `0.015278`, high action `1` = `0.634315`, midpoint = `0.324797`
- Total pairs: `89` (cap `43`, adj `46`)
- Order invariance (reversed rows): `True`

## Results
| Arm | Correct | Wrong | Abstain | Cap (C/W/A) | Adj (C/W/A) | Paired (C/W/A) | Singleton (C/W/A) |
|---|---:|---:|---:|---|---|---|---|
| primary | 84/89 | 3 | 2 | 40/2/1 | 44/1/1 | 74/0/2 | 10/3/0 |
| midpoint_control | 84/89 | 5 | 0 | 41/2/0 | 43/3/0 | 74/2/0 | 10/3/0 |
| reversed_control | 3/89 | 84 | 2 | 2/40/1 | 1/44/1 | 0/74/2 | 3/10/0 |
| majority_oracle | 46/89 | 43 | 0 | 0/43/0 | 46/0/0 | 38/38/0 | 8/5/0 |

## Gates
- `primary_ge_80_correct`: `True`
- `primary_zero_wrong`: `False`
- `primary_beats_majority`: `True`
- `order_invariant`: `True`
- `passed`: `False`

## Primary Mistakes
- `Philippines -> Manila` (cap, paired, score `0.000000`): predicted `None`, expected `2` (abstain)
- `Algeria -> Algiers` (cap, singleton, score `0.428571`): predicted `1`, expected `2` (wrong)
- `Switzerland -> Swiss` (adj, singleton, score `0.272727`): predicted `2`, expected `1` (wrong)
- `Tunisia -> Tunis` (cap, singleton, score `0.714286`): predicted `1`, expected `2` (wrong)
- `Philippines -> Filipino` (adj, paired, score `0.000000`): predicted `None`, expected `1` (abstain)

## Limitations
Directions of all 89 accepted pairs are supplied; morphology prior (normalized LCP after nav.key) is calibrated on a closed 240-probe local vocabulary; no live integration or downstream retrieval claim is made.
