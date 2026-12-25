# J99 Hidden Sibling Stress Test

Counterfactual missing-evidence stress test on J98: for each normalized source with two edges in the clean 89 pairs, remove one edge at a time and re-run the unchanged J98 selector afresh on the remaining 88 rows. Score ONLY the now-singleton sibling (76 targets).

## Setup
- J91 seeds: `23/25/31`, shuffle seed: `96`
- Startup local probes: `240` (bag sizes `[40, 40]`)
- Hub actions: `[1, 2]` (leaf inverses `[0, 3]`)
- Local mean LCP: low action `2` = `0.015278`, high action `1` = `0.634315`, midpoint = `0.324797`
- Vector coverage: local `80/80` (full=True), external `89/89` (full=True)
- Unaffected 87 stable (all 76 masks): `True`
- Order invariance (all 76 masks + clean): `True`

## Results (76 Masked Sibling Targets)
| Arm | Correct | Wrong | Abstain | cap (C/W/A) | adj (C/W/A) |
|---|---:|---:|---:|---|---|
| primary_masked_outer_veto | 58/76 | 0 | 18 | 31/0/7 | 27/0/11 |
| masked_j97_veto_control | 67/76 | 0 | 9 | 31/0/7 | 36/0/2 |
| masked_outer_only_control | 65/76 | 1 | 10 | 38/0/0 | 27/1/10 |
| clean_j98_control | 74/76 | 0 | 2 | 37/0/1 | 37/0/1 |

## Gates
- `target_count_76`: `True`
- `primary_ge_50_correct`: `True`
- `primary_zero_wrong`: `True`
- `all_unaffected_stable`: `True`
- `order_invariant`: `True`
- `full_local_coverage`: `True`
- `full_external_coverage`: `True`
- `j98_control_reproduced`: `True`
- `passed`: `True`

## Primary Masked Errors / Abstentions
- `Afghanistan -> Afghan` (removed `Afghanistan -> Kabul`, adj, score `0.545455`): predicted `None`, expected `1` (abstain)
- `Armenia -> Yerevan` (removed `Armenia -> Armenian`, cap, score `0.000000`): predicted `None`, expected `2` (abstain)
- `Cyprus -> Cypriot` (removed `Cyprus -> Nicosia`, adj, score `0.571429`): predicted `None`, expected `1` (abstain)
- `Cyprus -> Nicosia` (removed `Cyprus -> Cypriot`, cap, score `0.000000`): predicted `None`, expected `2` (abstain)
- `Ghana -> Ghanaian` (removed `Ghana -> Accra`, adj, score `0.625000`): predicted `None`, expected `1` (abstain)
- `Jordan -> Amman` (removed `Jordan -> Jordanian`, cap, score `0.000000`): predicted `None`, expected `2` (abstain)
- `Kazakhstan -> Kazakh` (removed `Kazakhstan -> Astana`, adj, score `0.600000`): predicted `None`, expected `1` (abstain)
- `Lebanon -> Lebanese` (removed `Lebanon -> Beirut`, adj, score `0.625000`): predicted `None`, expected `1` (abstain)
- `Moldova -> Chisinau` (removed `Moldova -> Moldovan`, cap, score `0.000000`): predicted `None`, expected `2` (abstain)
- `Nepal -> Nepalese` (removed `Nepal -> Kathmandu`, adj, score `0.625000`): predicted `None`, expected `1` (abstain)
- `Nigeria -> Abuja` (removed `Nigeria -> Nigerian`, cap, score `0.000000`): predicted `None`, expected `2` (abstain)
- `Philippines -> Filipino` (removed `Philippines -> Manila`, adj, score `0.000000`): predicted `None`, expected `1` (abstain)
- `Rwanda -> Kigali` (removed `Rwanda -> Rwandan`, cap, score `0.000000`): predicted `None`, expected `2` (abstain)
- `Scotland -> Scottish` (removed `Scotland -> Edinburgh`, adj, score `0.500000`): predicted `None`, expected `1` (abstain)
- `Sudan -> Sudanese` (removed `Sudan -> Khartoum`, adj, score `0.625000`): predicted `None`, expected `1` (abstain)
- `Uzbekistan -> Uzbek` (removed `Uzbekistan -> Tashkent`, adj, score `0.500000`): predicted `None`, expected `1` (abstain)
- `Wales -> Welsh` (removed `Wales -> Cardiff`, adj, score `0.200000`): predicted `None`, expected `1` (abstain)
- `Zimbabwe -> Harare` (removed `Zimbabwe -> Zimbabwean`, cap, score `0.000000`): predicted `None`, expected `2` (abstain)

## Decision Changes vs Clean J98
- Total changes: `18`
- `Afghanistan -> Afghan` (adj, score `0.545455`): clean=`1` (`paired_high`) -> masked=`None` (`outer_boundary_or_between`), expected=`1`
- `Armenia -> Yerevan` (cap, score `0.000000`): clean=`2` (`paired_low`) -> masked=`None` (`veto_disagree`), expected=`2`
- `Cyprus -> Cypriot` (adj, score `0.571429`): clean=`1` (`paired_high`) -> masked=`None` (`outer_boundary_or_between`), expected=`1`
- `Cyprus -> Nicosia` (cap, score `0.000000`): clean=`2` (`paired_low`) -> masked=`None` (`veto_disagree`), expected=`2`
- `Ghana -> Ghanaian` (adj, score `0.625000`): clean=`1` (`paired_high`) -> masked=`None` (`outer_boundary_or_between`), expected=`1`
- `Jordan -> Amman` (cap, score `0.000000`): clean=`2` (`paired_low`) -> masked=`None` (`veto_disagree`), expected=`2`
- `Kazakhstan -> Kazakh` (adj, score `0.600000`): clean=`1` (`paired_high`) -> masked=`None` (`outer_boundary_or_between`), expected=`1`
- `Lebanon -> Lebanese` (adj, score `0.625000`): clean=`1` (`paired_high`) -> masked=`None` (`outer_boundary_or_between`), expected=`1`
- `Moldova -> Chisinau` (cap, score `0.000000`): clean=`2` (`paired_low`) -> masked=`None` (`veto_disagree`), expected=`2`
- `Nepal -> Nepalese` (adj, score `0.625000`): clean=`1` (`paired_high`) -> masked=`None` (`outer_boundary_or_between`), expected=`1`
- `Nigeria -> Abuja` (cap, score `0.000000`): clean=`2` (`paired_low`) -> masked=`None` (`veto_disagree`), expected=`2`
- `Philippines -> Manila` (cap, score `0.000000`): clean=`None` (`paired_tie`) -> masked=`2` (`veto_agree`), expected=`2`
- `Rwanda -> Kigali` (cap, score `0.000000`): clean=`2` (`paired_low`) -> masked=`None` (`veto_disagree`), expected=`2`
- `Scotland -> Scottish` (adj, score `0.500000`): clean=`1` (`paired_high`) -> masked=`None` (`outer_boundary_or_between`), expected=`1`
- `Sudan -> Sudanese` (adj, score `0.625000`): clean=`1` (`paired_high`) -> masked=`None` (`outer_boundary_or_between`), expected=`1`
- `Uzbekistan -> Uzbek` (adj, score `0.500000`): clean=`1` (`paired_high`) -> masked=`None` (`outer_boundary_or_between`), expected=`1`
- `Wales -> Welsh` (adj, score `0.200000`): clean=`1` (`paired_high`) -> masked=`None` (`outer_boundary_or_between`), expected=`1`
- `Zimbabwe -> Harare` (cap, score `0.000000`): clean=`2` (`paired_low`) -> masked=`None` (`veto_disagree`), expected=`2`

## Limitations
Counterfactual missingness simulation on the known J96/J97/J98 development set (same closed vocabulary, no new holdout, no safety guarantee). Directions of all 89 accepted pairs are supplied; morphology prior (normalized LCP after nav.key) and static centroids use the 240-probe local vocabulary. No live integration, retrieval, or transformer inference claims.
