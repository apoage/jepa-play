# J148-fact-quarantine

PASS: **True**

## Config
- J91 seeds: `[23, 25, 31]`, shuffle seed: `96`
- J147 matched pairs: `57`, unique corrupt worlds: `40`
- J146 `j143_clean` requests: `330`
- Clean new quarantines: `0` (keys: `166`, vetoed fwd links: `19`)
- Corrupt world new quarantines: min=`2`, max=`4`

The 330 clean requests retained 101 one-step answers and 29 two-step answers. Each newly withheld link accounts for two table entries.

## Summaries
| Arm | Total | Correct | Wrong | Abstain | No-Ans Rate | Vetoed | Wrong Facts | Callbacks | Conflicts | Role Checks | Raw Reads | Mem Checks | Visuals OK |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `j147_clean` | 57 | 38 | 0 | 19 | 0.3333 | 0 | 0 | 0 | 0 | 57 | 285 | 285 | True |
| `j147_corrupt` | 57 | 0 | 0 | 57 | 1.0000 | 0 | 0 | 0 | 0 | 57 | 285 | 285 | True |
| `j146_j143_clean` | 330 | 130 | 0 | 200 | 0.6061 | 38 | 0 | 46 | 0 | 330 | 1300 | 1300 | True |

## Transitions vs J147 Corrupt
- `wrong->abstain`: 57

## Parity
- `j147_clean`: `{'ok': True, 'n_checked': 57, 'mismatches': []}`
- `j146_j143_clean`: `{'ok': True, 'n_checked': 330, 'mismatches': []}`

## Gates
- `exact_coverage`: True
- `all_57_altered_edges_accepted`: True
- `corrupt_57_abstain_zero_facts`: True
- `no_goal_vetoes_on_witnesses`: True
- `both_directions_withheld_all_57`: True
- `support_unchanged_no_asymmetric_or_unrelated`: True
- `j147_clean_exact_parity`: True
- `j146_j143_clean_exact_parity`: True
- `zero_wrong_answers_all_arms`: True
- `zero_wrong_facts_all_arms`: True
- `complete_ordered_visuals`: True
- `one_membership_per_goal_read`: True
- `pass`: True

## Disclosures
- Fixed pool and J91 seeds [23, 25, 31], shuffle seed 96.
- Selected accepted faults: targets exactly J147's 57 aa=1 altered directions, not a population error rate.
- Repeated worlds: some (a, b) swapped worlds appear twice if both directions had aa=1.
- Post-compilation relabeling and build-time quarantine only (no upstream re-induction).
- No generalization claims beyond this compiled store.
