# J151-pool-sweep

PASS: **False**

## Config
- J91 seeds: `[23, 25, 31]`, shuffle seed: `96`
- Pools: `44 x 39` = `1716` distinct worlds
- Partition: selected J150=`40`, remaining=`1676`
- Clean usable links: fwd=`64/83`, rev=`64/83`, goal_allowed=`64/83`

## Partition Summary
| Partition | Worlds | Altered | Alt Fwd WH | Alt Rev WH | Alt Goal Veto | Unrel Links | Unrel Fwd +/− | Unrel Rev +/− | Unrel Goal +/− | Asym | Inv |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: |
| `all` | 1716 | 3432 | 3432 | 3432 | 3432 | 135999 | 0/111 | 0/111 | 0/111 | 0 | 0 |
| `selected_40` | 40 | 80 | 80 | 80 | 80 | 3238 | 0/0 | 0/0 | 0/0 | 0 | 0 |
| `remaining_1676` | 1676 | 3352 | 3352 | 3352 | 3352 | 132761 | 0/111 | 0/111 | 0/111 | 0 | 0 |

## Gates
- `exact_clean_and_1716_coverage`: True
- `clean_64_of_83_matches_j150`: True
- `all_3432_altered_withheld_both_ways`: True
- `all_3432_altered_vetoed_as_goals`: True
- `exact_unrelated_factual_parity`: False
- `exact_unrelated_goal_parity`: False
- `no_asymmetric_or_invented_values`: True
- `support_unchanged_vs_raw`: True
- `pass`: False

## Unrelated Change Examples (20)
- `bangladeshi|abuja` link=78 kind=fwd 1->0
- `bangladeshi|abuja` link=78 kind=rev 1->0
- `bangladeshi|abuja` link=78 kind=goal 1->0
- `bangladeshi|accra` link=78 kind=fwd 1->0
- `bangladeshi|accra` link=78 kind=rev 1->0
- `bangladeshi|accra` link=78 kind=goal 1->0
- `bangladeshi|amman` link=78 kind=fwd 1->0
- `bangladeshi|amman` link=78 kind=rev 1->0
- `bangladeshi|amman` link=78 kind=goal 1->0
- `bangladeshi|astana` link=78 kind=fwd 1->0
- `bangladeshi|astana` link=78 kind=rev 1->0
- `bangladeshi|astana` link=78 kind=goal 1->0
- `bangladeshi|baku` link=78 kind=fwd 1->0
- `bangladeshi|baku` link=78 kind=rev 1->0
- `bangladeshi|baku` link=78 kind=goal 1->0
- `bangladeshi|beirut` link=78 kind=fwd 1->0
- `bangladeshi|beirut` link=78 kind=rev 1->0
- `bangladeshi|beirut` link=78 kind=goal 1->0
- `bangladeshi|bratislava` link=78 kind=fwd 1->0
- `bangladeshi|bratislava` link=78 kind=rev 1->0

## Altered Leak Examples (0)
- None.

## Disclosures
- Fixed pool and J91 seeds [23, 25, 31], shuffle seed 96.
- Post-compilation relabeling and build-time role-pool scratch + quarantine audit only.
- No live query execution, no live response or generalization claims.
