# J154-access-split

PASS: **True**

## Config
- J91 seeds: `[23, 25, 31]`, shuffle seed: `96`
- Pairs: `549` (`touched=45`, `unrelated=504`) across `111` worlds
- Cold live no-reply calls: `2196` (BB/II/FI/GI per pair; no hybrid quarantine rebuild)
- Interned unique records: `55`

## Pattern Counts
- Overall: `{'facts_only': 309, 'goal_only': 240}`

| Partition | Pattern | Total | Restored Ans | Abstain Chg | Other Chg | Nonmatching |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `touched` | `facts_only` | 21 | 21 | 0 | 0 | 0 |
| `touched` | `goal_only` | 24 | 16 | 8 | 0 | 0 |
| `touched` | `interaction` | 0 | 0 | 0 | 0 | 0 |
| `unrelated` | `facts_only` | 288 | 288 | 0 | 0 | 0 |
| `unrelated` | `goal_only` | 216 | 144 | 72 | 0 | 0 |
| `unrelated` | `interaction` | 0 | 0 | 0 | 0 | 0 |

## Touched Abstention Changes Still Different From Clean
| World | QID | Pattern | Clean Rsn | BB Rsn | II Rsn | FI Rsn | GI Rsn | Transition |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| `bangladeshi|baku` | 270 | `goal_only` | `answered` | `unverified_goal_role` | `evidence_withheld` | `unverified_goal_role` | `evidence_withheld` | `unverified_goal_role->evidence_withheld` |
| `bangladeshi|baku` | 275 | `goal_only` | `answered` | `unverified_goal_role` | `evidence_withheld` | `unverified_goal_role` | `evidence_withheld` | `unverified_goal_role->evidence_withheld` |
| `belarusian|caracas` | 546 | `goal_only` | `answered` | `unverified_goal_role` | `evidence_withheld` | `unverified_goal_role` | `evidence_withheld` | `unverified_goal_role->evidence_withheld` |
| `belarusian|caracas` | 551 | `goal_only` | `answered` | `unverified_goal_role` | `evidence_withheld` | `unverified_goal_role` | `evidence_withheld` | `unverified_goal_role->evidence_withheld` |
| `croatian|bratislava` | 486 | `goal_only` | `answered` | `unverified_goal_role` | `evidence_withheld` | `unverified_goal_role` | `evidence_withheld` | `unverified_goal_role->evidence_withheld` |
| `croatian|bratislava` | 491 | `goal_only` | `answered` | `unverified_goal_role` | `evidence_withheld` | `unverified_goal_role` | `evidence_withheld` | `unverified_goal_role->evidence_withheld` |

## Gates
- `complete_distinct_549_incl_45_touched`: True
- `exact_bb_ii_parity_to_j153`: True
- `single_channel_explains_all_pairs`: True
- `zero_wrong_answers_everywhere`: True
- `zero_wrong_facts_everywhere`: True
- `ordered_visual_coverage`: True
- `one_membership_per_goal_read`: True
- `pass`: True

## Disclosures
- Fixed pool and J91 seeds [23, 25, 31], shuffle seed 96.
- Post-compilation relabeling and build-time role-pool/foreign-pool + quarantine only.
- Selected repeated development changes (all 549 J153 changed world/request pairs).
- No generalization claims beyond this compiled store.
