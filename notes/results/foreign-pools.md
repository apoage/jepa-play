# J152-foreign-pools

PASS: **True**

## Config
- J91 seeds: `[23, 25, 31]`, shuffle seed: `96`
- Local action means: `{'1': 0.6343154761904761, '2': 0.015277777777777779}`
- Pools: `44 x 39` = `1716` distinct worlds
- Partition: selected J150=`40`, remaining=`1676`
- Clean usable links: fwd=`64/83`, rev=`64/83`, goal_allowed=`64/83`
- Clean foreign exclusions: `0`
- World foreign exclusions: total=`1299` across `1299` worlds

## Partition Summary
| Partition | Worlds | Altered | Alt Fwd WH | Alt Rev WH | Alt Goal Veto | Unrel Links | Unrel Fwd +/− | Unrel Rev +/− | Unrel Goal +/− | Asym | Inv |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: |
| `all` | 1716 | 3432 | 3432 | 3432 | 3432 | 135999 | 0/0 | 0/0 | 0/0 | 0 | 0 |
| `selected_40` | 40 | 80 | 80 | 80 | 80 | 3238 | 0/0 | 0/0 | 0/0 | 0 | 0 |
| `remaining_1676` | 1676 | 3352 | 3352 | 3352 | 3352 | 132761 | 0/0 | 0/0 | 0/0 | 0 | 0 |

## Unrelated Changes vs J151
- Forward: recovered=`111`, new_loss=`0`, new_gain=`0`, gain_lost=`0`
- Reverse: recovered=`111`, new_loss=`0`, new_gain=`0`, gain_lost=`0`
- Goal: recovered=`111`, new_loss=`0`, new_gain=`0`, gain_lost=`0`

## Gates
- `exact_clean_and_1716_coverage`: True
- `exact_clean_masks_equal_j151`: True
- `clean_64_of_83_matches_j150`: True
- `all_3432_altered_withheld_both_ways`: True
- `all_3432_altered_vetoed_as_goals`: True
- `exact_unrelated_factual_parity`: True
- `exact_unrelated_goal_parity`: True
- `no_asymmetric_or_invented_values`: True
- `support_unchanged_vs_raw`: True
- `pass`: True

## Unrelated Change Examples (0)
- None.

## Altered Leak Examples (0)
- None.

## Disclosures
- Fixed pool and J91 seeds [23, 25, 31], shuffle seed 96.
- Post-compilation relabeling and build-time foreign-pool exclusion + quarantine audit only.
- Development suite; no live query execution, no live response or generalization claims.
