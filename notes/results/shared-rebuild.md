# J140 Shared Rebuild

PASS: **False**

## Config
- J91 frozen seeds: [23, 25, 31]
- J133 shuffle seed: 96
- Hub actions: [1, 2], leaf inverses: [0, 3]
- Raw entries: 166, clean accepted fwd links: 64
- Clean requests: 330, eligible faults: 166

## Clean Arm (330 external, fresh rebuild, no reply)
- Parity vs J139: 330/330
- Correct: 144, Wrong: 0, Wrong facts: 0
- Abstentions: 186, Callbacks: 46, Conflicts flagged: 0
- Raw reads: 1490, Membership checks: 1490, Visuals OK: True

## Rebuilt Fault Arm (166 J138 swaps, fresh J102 + J131 per swap)
- Correct: 0, Wrong: 49, Silent wrong: 49, Wrong facts: 0
- Abstentions: 117, Callbacks: 0, Conflicts flagged: 0
- Swapped fwd links surviving filter: total=8, hist=`{'0': 160, '1': 4, '2': 2}`
- Wrong answers despite both swapped links rejected: 47
- Accepted fwd links per world: min=60, max=64
- Transitions vs J139 matched control: `{'abstain->abstain': 117, 'wrong->wrong': 49}`
- Raw reads: 830, Membership checks: 830, Visuals OK: True

## Gates
- `clean_parity_330`: True
- `clean_correct_144`: True
- `clean_zero_wrong`: True
- `clean_zero_conflicts`: True
- `fault_zero_silent_wrong`: False
- `fault_zero_wrong_facts`: True
- `visuals_complete_ordered_all_cases`: True
- `one_membership_check_per_goal_read`: True
- `pass`: False

## Limitations
- Fixed post-anonymous-compilation intervention (J91 seeds 23/25/31, J133 shuffle 96).
- One deterministic opposite-role swap partner per request from J138.
- No upstream re-induction of anonymous compilation or generalization claims.
