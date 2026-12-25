# J97 Static Agreement Veto

Evaluates whether frozen static token rows (`glimmer-tokens`, float64, first tokenization, all pieces) can veto unreliable J96 singleton labels.

## Setup
- J91 seeds: `23/25/31`, shuffle seed: `96`
- Startup local probes: `240` (bag sizes `[40, 40]`)
- Hub actions: `[1, 2]` (leaf inverses `[0, 3]`)
- Local mean LCP: low action `2` = `0.015278`, high action `1` = `0.634315`, midpoint = `0.324797`
- Vector coverage: local `80/80` (full=True), external `89/89` (full=True)
- Order invariance (reversed rows): `True`

## Results
| Arm | Correct | Wrong | Abstain | Paired (C/W/A) | Singleton (C/W/A) |
|---|---:|---:|---:|---|---|
| primary_veto | 83/89 | 1 | 5 | 74/0/2 | 9/1/3 |
| j96_control | 84/89 | 3 | 2 | 74/0/2 | 10/3/0 |
| static_alone_control | 85/89 | 2 | 2 | 74/0/2 | 11/2/0 |

## Gates
- `primary_ge_80_correct`: `True`
- `primary_zero_wrong`: `False`
- `order_invariant`: `True`
- `full_local_coverage`: `True`
- `full_external_coverage`: `True`
- `j96_control_reproduced`: `True`
- `passed`: `False`

## Singleton Decisions
| Pair | Role | Expected | LCP | J96 | cos(1) | cos(2) | Static | Veto | Reason |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Jamaica -> Jamaican` | adj | 1 | 0.875000 | 1 | 0.201607 | 0.096186 | 1 | 1 | veto_agree |
| `Mongolia -> Mongolian` | adj | 1 | 0.888889 | 1 | 0.184413 | 0.094223 | 1 | 1 | veto_agree |
| `Libya -> Tripoli` | cap | 2 | 0.000000 | 2 | 0.029920 | 0.054587 | 2 | 2 | veto_agree |
| `Algeria -> Algiers` | cap | 2 | 0.428571 | 1 | 0.056878 | 0.036785 | 1 | 1 | veto_agree |
| `Tanzania -> Tanzanian` | adj | 1 | 0.888889 | 1 | 0.145515 | 0.063942 | 1 | 1 | veto_agree |
| `Honduras -> Honduran` | adj | 1 | 0.875000 | 1 | 0.127629 | 0.061339 | 1 | 1 | veto_agree |
| `Paraguay -> Paraguayan` | adj | 1 | 0.800000 | 1 | 0.178779 | 0.073571 | 1 | 1 | veto_agree |
| `Angola -> Luanda` | cap | 2 | 0.000000 | 2 | 0.053836 | 0.072605 | 2 | 2 | veto_agree |
| `Switzerland -> Swiss` | adj | 1 | 0.272727 | 2 | 0.228989 | 0.126266 | 1 | None | veto_disagree |
| `Oman -> Muscat` | cap | 2 | 0.000000 | 2 | 0.043022 | 0.042392 | 1 | None | veto_disagree |
| `Tunisia -> Tunis` | cap | 2 | 0.714286 | 1 | 0.079646 | 0.141164 | 2 | None | veto_disagree |
| `Qatar -> Qatari` | adj | 1 | 0.833333 | 1 | 0.080594 | 0.059929 | 1 | 1 | veto_agree |
| `Taiwan -> Taiwanese` | adj | 1 | 0.666667 | 1 | 0.221469 | 0.094202 | 1 | 1 | veto_agree |

## Primary Veto Mistakes / Abstentions
- `Philippines -> Manila` (cap, paired, score `0.000000`): predicted `None`, expected `2` (abstain)
- `Algeria -> Algiers` (cap, singleton, score `0.428571`): predicted `1`, expected `2` (wrong)
- `Switzerland -> Swiss` (adj, singleton, score `0.272727`): predicted `None`, expected `1` (abstain)
- `Oman -> Muscat` (cap, singleton, score `0.000000`): predicted `None`, expected `2` (abstain)
- `Tunisia -> Tunis` (cap, singleton, score `0.714286`): predicted `None`, expected `2` (abstain)
- `Philippines -> Filipino` (adj, paired, score `0.000000`): predicted `None`, expected `1` (abstain)

## Limitations
Directions of all 89 accepted pairs are supplied; morphology prior (normalized LCP after nav.key) and static centroids are built on the closed 240-probe local vocabulary; evaluated on the known J96 set with no new holdout and no live integration or downstream retrieval claim.
