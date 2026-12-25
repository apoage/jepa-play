# J139 Goal Presence

PASS: **True**

## Config
- J91 frozen seeds: [23, 25, 31]
- J133 shuffle seed: 96
- Hub actions: [1, 2], leaf inverses: [0, 3]
- Pristine presence keys (incl. rejected tombstones): 166
- Clean requests: 330, eligible faults: 166

## Clean Arm (330 external, no reply)
- Parity vs J138: 330/330
- Correct: 144, Wrong: 0, Wrong facts: 0
- Abstentions: 186, Callbacks: 46, Conflicts flagged: 0
- Raw reads: 1490, Membership checks: 1490, Visuals OK: True

## Isolated Fault Arm (166 J138 swaps, pristine keys)
- Conflicts flagged: 166/166
- Wrong: 0, Wrong facts: 0, Callbacks: 0
- Single aligned visual each: True, Visuals OK: True
- Raw reads: 204, Membership checks: 204

## Matched-Corruption Control (166 J138 swaps, relabeled keys)
- Parity vs J138 fault arm: 166/166
- Correct: 0, Wrong: 49, Abstentions: 117
- Wrong facts: 0, Callbacks: 0, Conflicts flagged: 0
- Raw reads: 830, Membership checks: 830, Visuals OK: True
- Transitions (clean->control): `{'abstain->abstain': 64, 'abstain->wrong': 13, 'correct->abstain': 53, 'correct->wrong': 36}`

## Gates
- `clean_parity_330`: True
- `clean_correct_144`: True
- `clean_zero_wrong`: True
- `clean_zero_conflicts`: True
- `all_166_faults_flagged`: True
- `fault_zero_callbacks`: True
- `fault_zero_facts`: True
- `fault_single_visual_each`: True
- `ctrl_reproduces_j138_case_by_case`: True
- `visuals_complete_ordered_all_arms`: True
- `one_membership_check_per_goal_read`: True
- `pass`: True

## Limitations
- Fixed fixture (J91 seeds 23/25/31, J133 shuffle 96) and one deterministic swap partner per request.
- Goal-only corruption; no claim about joint corruption of the factual store.
- Clean and isolated requests check the live factual key view once per raw goal read, including misses. Only the matched control constructs a relabeled set during fixture setup.
- Cannot detect identical support corruption (demonstrated by matched-corruption control reproducing 49 wrong and 117 abstentions).
- Cannot detect within-role changes that preserve key presence in the factual table.
