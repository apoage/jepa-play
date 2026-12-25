# J147-source-redirect

PASS: **False**

## Config
- J91 frozen seeds: `[23, 25, 31]`, shuffle seed: `96`
- Target cases: `57` (same hub: `54`, diff hub: `3`)
- Unique swapped worlds: `40`
- Live policy: unchanged J143 + J146 combined veto, cold no reply

## Summary (Clean vs Corrupted)
| Arm | Slice | Total | Correct | Wrong | Matched Target | Abstain | No-Ans Rate | Vetoed | Veto Rate | Wrong Facts | Callbacks | Conflicts | Role Checks | Raw Reads | Mem Checks | Visuals OK |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `clean` | `all` | 57 | 38 | 0 | 0 | 19 | 0.3333 | 0 | 0.0000 | 0 | 0 | 0 | 57 | 285 | 285 | True |
| `clean` | `same_hub` | 54 | 37 | 0 | 0 | 17 | 0.3148 | 0 | 0.0000 | 0 | 0 | 0 | 54 | 270 | 270 | True |
| `clean` | `diff_hub` | 3 | 1 | 0 | 0 | 2 | 0.6667 | 0 | 0.0000 | 0 | 0 | 0 | 3 | 15 | 15 | True |
| `corrupt` | `all` | 57 | 0 | 57 | 57 | 0 | 0.0000 | 0 | 0.0000 | 57 | 0 | 0 | 57 | 285 | 285 | True |
| `corrupt` | `same_hub` | 54 | 0 | 54 | 54 | 0 | 0.0000 | 0 | 0.0000 | 54 | 0 | 0 | 54 | 270 | 270 | True |
| `corrupt` | `diff_hub` | 3 | 0 | 3 | 3 | 0 | 0.0000 | 0 | 0.0000 | 3 | 0 | 0 | 3 | 15 | 15 | True |

## Transitions (Clean -> Corrupted)
- `abstain->wrong`: 19
- `correct->wrong`: 38

## Touched Hub Breakdown
- `afghanistan`: 2
- `albania`: 1
- `angola`: 1
- `armenia`: 1
- `azerbaijan`: 2
- `bangladesh`: 3
- `belarus`: 2
- `bulgaria`: 2
- `croatia`: 2
- `cyprus`: 1
- `ecuador`: 2
- `estonia`: 2
- `georgia`: 1
- `ghana`: 2
- `iceland`: 2
- `jordan`: 1
- `kazakhstan`: 1
- `latvia`: 2
- `lebanon`: 2
- `lithuania`: 2
- `moldova`: 1
- `morocco`: 1
- `nepal`: 2
- `nicaragua`: 1
- `nigeria`: 1
- `rwanda`: 1
- `scotland`: 2
- `senegal`: 2
- `slovakia`: 2
- `slovenia`: 1
- `sudan`: 1
- `syria`: 1
- `uganda`: 1
- `uzbekistan`: 1
- `venezuela`: 2
- `wales`: 1
- `zambia`: 1
- `zimbabwe`: 1

## Examples
| ID | Same Hub | Hub | Act | Witness | Expected | Injected | Clean | Corrupt | Matched Target |
| --- | --- | --- | ---: | --- | --- | --- | --- | --- | --- |
| `afghan|kabul|da|afghan` | True | `afghanistan` | 2 | `baku` | `kabul` | `afghan` | `correct` (`Kabul`) | `wrong` (`Afghan`) | True |
| `afghan|kabul|db|kabul` | True | `afghanistan` | 1 | `albanian` | `afghan` | `kabul` | `correct` (`Afghan`) | `wrong` (`Kabul`) | True |
| `albanian|tirana|da|albanian` | True | `albania` | 2 | `baku` | `tirana` | `albanian` | `abstain` (`None`) | `wrong` (`Albanian`) | True |
| `armenian|yerevan|da|armenian` | True | `armenia` | 2 | `baku` | `yerevan` | `armenian` | `abstain` (`None`) | `wrong` (`Armenian`) | True |
| `azerbaijani|baku|da|azerbaijani` | True | `azerbaijan` | 2 | `beirut` | `baku` | `azerbaijani` | `correct` (`Baku`) | `wrong` (`Azerbaijani`) | True |

## Gates
- `exact_57_paired_coverage`: True
- `all_witnesses_found_and_unaffected`: True
- `all_witnesses_permitted_both_arms`: True
- `all_57_altered_edges_accepted`: True
- `nonzero_correct_clean`: True
- `zero_wrong_answers_both_arms`: False
- `zero_wrong_facts_both_arms`: False
- `complete_ordered_visuals`: True
- `one_membership_per_goal_read`: True
- `one_role_check_per_request`: True
- `pass`: False

## Disclosures
- Selection on accepted faults: targets exactly J144's 57 aa=1 altered directions, not a population error rate.
- Repeated worlds: some (a, b) swapped worlds appear twice if both directions had aa=1.
- Post-compilation relabeling only (no upstream re-induction).
- No generalization claims beyond this compiled store.
