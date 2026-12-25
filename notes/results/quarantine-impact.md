# J149-quarantine-impact

PASS: **False**

## Config
- J91 seeds: `[23, 25, 31]`, shuffle seed: `96`
- Requests per world: `330`, distinct corrupt worlds: `40`
- Total corrupt evaluations: `13200`
- Clean summary: correct=`130`, wrong=`0`, abstain=`200`, wrong_facts=`0`

## Aggregate Impact (40 worlds x 330 requests = 13,200)
| Partition | Total | Correct | Wrong | Abstain | Changed | Lost 1h | Lost 2h | Gained 1h | Gained 2h | Wrong Facts | Callbacks | Mem Checks | Raw Reads | Visuals OK |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `touched` | 516 | 60 | 0 | 456 | 311 | 141 | 61 | 0 | 0 | 0 | 6 | 1432 | 1432 | True |
| `unrelated` | 12684 | 4926 | 0 | 7758 | 14 | 6 | 6 | 0 | 0 | 0 | 1792 | 49928 | 49928 | True |

## Transitions (clean -> corrupt)
- `touched`: `{'abstain->abstain': 254, 'correct->abstain': 202, 'correct->correct': 60}`
- `unrelated`: `{'abstain->abstain': 7746, 'correct->abstain': 12, 'correct->correct': 4926}`

## Gates
- `complete_distinct_coverage`: True
- `clean_parity_with_j148`: True
- `nonzero_unrelated_correct_per_world`: True
- `exact_unrelated_response_parity`: False
- `zero_wrong_answers_everywhere`: True
- `zero_wrong_facts_everywhere`: True
- `ordered_visual_coverage`: True
- `one_membership_per_goal_read`: True
- `quarantine_support_invariants`: True
- `pass`: False

## Disclosures
- Fixed pool and J91 seeds [23, 25, 31], shuffle seed 96.
- Selected repeated faults: uses J148's 40 distinct corrupt worlds where at least one swapped direction had aa=1.
- Post-compilation relabeling and build-time quarantine only (no upstream re-induction).
- Compares damaged-store plus build-time quarantine against live clean; does not isolate quarantine causally from corruption alone (no unquarantined damaged control).
- No generalization claims beyond this compiled store.
