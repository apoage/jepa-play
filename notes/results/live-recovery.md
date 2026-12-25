# J153-live-recovery

PASS: **False**

## Config
- J91 seeds: `[23, 25, 31]`, shuffle seed: `96`
- Requests per world: `330`, selected worlds: `111`
- Evaluations per arm: `36630` (paired J150 baseline vs J152 intervention)
- Interned unique records: `470`

## Aggregate Paired Impact
| Partition | Total | Base Chg | Intv Chg | Arm Diff | Base Lost 1h/2h | Intv Lost 1h/2h | Restored 1h/2h | Still Lost 1h/2h | New Lost 1h/2h | Base Wrong | Intv Wrong | Base WF | Intv WF |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `touched` | 2628 | 1361 | 1322 | 45 | 745/511 | 719/500 | 26/11 | 719/500 | 0/0 | 0 | 0 | 0 | 0 |
| `unrelated` | 34002 | 504 | 0 | 504 | 216/216 | 0/0 | 216/216 | 0/0 | 0/0 | 0 | 0 | 0 | 0 |

## Transitions
- `touched` base: `{'abstain->abstain': 752, 'correct->abstain': 1256, 'correct->correct': 620}`
- `touched` intv: `{'abstain->abstain': 752, 'correct->abstain': 1219, 'correct->correct': 657}`
- `unrelated` base: `{'abstain->abstain': 21448, 'correct->abstain': 432, 'correct->correct': 12122}`
- `unrelated` intv: `{'abstain->abstain': 21448, 'correct->correct': 12554}`
- `unrelated` paired: `{'abstain:abstain->abstain': 21448, 'correct:abstain->correct': 432, 'correct:correct->correct': 12122}`

## Gates
- `complete_distinct_coverage`: True
- `both_clean_arms_equal_j148`: True
- `baseline_unrelated_correct_to_abstain_gt0`: True
- `j152_unrelated_matches_clean`: True
- `touched_unchanged_between_arms`: False
- `zero_wrong_answers_everywhere`: True
- `zero_wrong_facts_everywhere`: True
- `ordered_visual_coverage`: True
- `one_membership_per_goal_read`: True
- `pass`: False

## Disclosures
- Fixed pool and J91 seeds [23, 25, 31], shuffle seed 96.
- Post-compilation relabeling and build-time role-pool/foreign-pool + quarantine only.
- Selected repeated development faults (all 111 worlds with unrelated J151 forward loss).
- No generalization claims beyond this compiled store.
