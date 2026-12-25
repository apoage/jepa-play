# J119 Owner Stop (Same-Owner Skip + Early Conflict Termination)

Goal-stage only test on the exact J118 165 distinct clean cases and 341 separate reciprocal addition worlds. After one verified owner is found, untried actions belonging to that same learned owner are skipped; probing continues on other owners until a second distinct verified owner is found (immediate conflict + abstention) or the order is exhausted. No skipping on misses or inverse failures.

## Clean Summary (165 Distinct Exemplars)
| Arm / Metric | Calls (Max) | Notes |
|---|---:|---|
| `first_hit` | 474 (5) | Parity: 165/165 |
| `all_owners` | 826 (6) | Exhaustive baseline |
| `owner_stop` | 745 (5) | Saved 81 vs exhaustive; skipped 44 actions in 44 cases |
| Lower bound (no side info, verified support) | 743 | Excess: 2 calls across 2 cases |
| Supported / Missing / False conflicts | 129 / 36 / 0 | Parity vs `all_owners`: 165/165 |

## Fault Summary (341 Reciprocal Addition Worlds)
| Arm / Metric | Calls (Max) | Notes |
|---|---:|---|
| `first_hit` | 785 (4) | Silently wrong: 70/341 |
| `all_owners` | 2120 (7) | Flagged: 341/341 |
| `owner_stop` | 1681 (6) | Flagged & abstained: 341/341; missed/wrong: 0/0; saved 439 vs exhaustive |

## Lower-Bound Excess Explanation
Clean `owner_stop` exceeds the oracle lower bound by **2 calls** across **2 cases**. Each unsupported case requires four probes. Each supported case requires a forward and reverse read plus one probe per action of every other role, since any unchecked alternative could hide a conflict. In both excess cases the chosen order tried a missing action before a successful action of the same role. A different order could change that cost.

## Gates
- `clean_exact_parity_all_165`: `True`
- `all_faults_flagged_and_abstained`: `True`
- `no_case_more_calls_than_exhaustive`: `True`
- `clean_calls_le_770`: `True`
- `fault_calls_le_1850`: `True`
- `passed`: `True`

## J118 Parity
`{'compared': True, 'clean_checked': 165, 'fault_checked': 341, 'clean_mismatches': 0, 'fault_mismatches': 0, 'exact_parity': True}`

## Disclosure
Fixed 4-action hub-and-leaf topology with closed prefiltered J100 anonymous evidence (83 bidirectional links / 166 directed keys). Single partner per fault action. Goal-stage only (no source, answer, or visual claims). Skipping same-owner actions and stopping on a second verified owner catches conflicting reciprocal additions that leave clean links intact, but cannot catch replacements that leave only one owner or guarantee correctness on unsupported goals.
