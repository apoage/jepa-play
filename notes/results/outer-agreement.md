# J98 Outer Agreement (Post Hoc)

Post hoc hypothesis on the known J96/J97 development set (no new holdout, no safety guarantee): for SINGLETONS only, keep J97 static agreement only if normalized LCP is strictly below `low_mean` or strictly above `high_mean`; abstain on either boundary or in between.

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
| primary_outer_veto | 83/89 | 0 | 6 | 74/0/2 | 9/0/4 |
| j97_veto_control | 83/89 | 1 | 5 | 74/0/2 | 9/1/3 |
| outer_only_control | 84/89 | 1 | 4 | 74/0/2 | 10/1/2 |

## Gates
- `primary_ge_80_correct`: `True`
- `primary_zero_wrong`: `True`
- `order_invariant`: `True`
- `full_local_coverage`: `True`
- `full_external_coverage`: `True`
- `j97_control_reproduced`: `True`
- `passed`: `True`

## Decision Differences: outer_veto vs outer_only
- `Oman -> Muscat` (cap, singleton, score `0.000000`): outer_veto=`None` (`veto_disagree`), outer_only=`2` (`outer_below_low`), expected=`2`
- `Tunisia -> Tunis` (cap, singleton, score `0.714286`): outer_veto=`None` (`veto_disagree`), outer_only=`1` (`outer_above_high`), expected=`2`

## Singleton Decisions
| Pair | Role | Expected | LCP | Outer | J97 Veto | Outer Only | Outer Veto | Reason |
|---|---|---:|---:|---|---:|---:|---:|---|
| `Jamaica -> Jamaican` | adj | 1 | 0.875000 | True | 1 | 1 | 1 | veto_agree |
| `Mongolia -> Mongolian` | adj | 1 | 0.888889 | True | 1 | 1 | 1 | veto_agree |
| `Libya -> Tripoli` | cap | 2 | 0.000000 | True | 2 | 2 | 2 | veto_agree |
| `Algeria -> Algiers` | cap | 2 | 0.428571 | False | 1 | None | None | outer_boundary_or_between |
| `Tanzania -> Tanzanian` | adj | 1 | 0.888889 | True | 1 | 1 | 1 | veto_agree |
| `Honduras -> Honduran` | adj | 1 | 0.875000 | True | 1 | 1 | 1 | veto_agree |
| `Paraguay -> Paraguayan` | adj | 1 | 0.800000 | True | 1 | 1 | 1 | veto_agree |
| `Angola -> Luanda` | cap | 2 | 0.000000 | True | 2 | 2 | 2 | veto_agree |
| `Switzerland -> Swiss` | adj | 1 | 0.272727 | False | None | None | None | outer_boundary_or_between |
| `Oman -> Muscat` | cap | 2 | 0.000000 | True | None | 2 | None | veto_disagree |
| `Tunisia -> Tunis` | cap | 2 | 0.714286 | True | None | 1 | None | veto_disagree |
| `Qatar -> Qatari` | adj | 1 | 0.833333 | True | 1 | 1 | 1 | veto_agree |
| `Taiwan -> Taiwanese` | adj | 1 | 0.666667 | True | 1 | 1 | 1 | veto_agree |

## Primary Outer Veto Mistakes / Abstentions
- `Philippines -> Manila` (cap, paired, score `0.000000`): predicted `None`, expected `2` (abstain)
- `Algeria -> Algiers` (cap, singleton, score `0.428571`): predicted `None`, expected `2` (abstain)
- `Switzerland -> Swiss` (adj, singleton, score `0.272727`): predicted `None`, expected `1` (abstain)
- `Oman -> Muscat` (cap, singleton, score `0.000000`): predicted `None`, expected `2` (abstain)
- `Tunisia -> Tunis` (cap, singleton, score `0.714286`): predicted `None`, expected `2` (abstain)
- `Philippines -> Filipino` (adj, paired, score `0.000000`): predicted `None`, expected `1` (abstain)

## Limitations
Explicitly post hoc hypothesis derived after observing J97's shared mistake; no new holdout and no safety guarantee. Directions of all 89 accepted pairs are supplied; morphology prior (normalized LCP after nav.key) and static centroids are built on the closed 240-probe local vocabulary; evaluated on the known J96/J97 set with no live integration or downstream retrieval claim.
