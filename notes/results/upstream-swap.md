# J141 Upstream Swap

PASS: **False**

## Config
- J91 frozen seeds: [23, 25, 31]
- J133 shuffle seed: 96
- Hub actions: [1, 2], leaf inverses: [0, 3]
- Untyped pairs: 89
- Clean raw fwd: 83, clean accepted fwd: 64
- Fault worlds: 166 (noop=6, changed=160)

## Clean Arm (330 external, cold no reply)
- Parity vs J140: 330/330
- Correct: 144, Wrong: 0, Wrong facts: 0
- Abstentions: 186, Callbacks: 46, Conflicts: 0
- Raw reads: 1490, Membership checks: 1490, Visuals OK: True

## Fault Arms (166 J138 swaps)
The 160 changed requests cover 79 distinct exchanges of destination names. On these same requests, 25 of the 47 previous errors became abstentions and 0 became correct answers.

- No-op worlds (6): parity_vs_clean=6/6, correct=3, wrong=0, silent_wrong=0, wrong_facts=0, role={'unchanged': 6}
- Changed worlds (160): correct=0, wrong=22, silent_wrong=22, wrong_facts=0, abstentions=138, callbacks=50, conflicts=0, role={'missing': 66, 'redirected': 94}
- Changed transitions vs J140: `{'abstain->abstain': 113, 'wrong->abstain': 25, 'wrong->wrong': 22}`
- All fault reads=764, checks=764, visuals_ok=True

## Gates
- `clean_parity_330_vs_j140`: True
- `clean_correct_144`: True
- `noop_parity_exact`: True
- `changed_nonzero_coverage`: True
- `changed_zero_silent_wrong`: False
- `changed_zero_wrong_facts`: True
- `visuals_complete_ordered_all_cases`: True
- `one_membership_check_per_goal_read`: True
- `pass`: False

## Limitations
- Fixed fixture (J91 seeds 23/25/31, J133 shuffle 96) and one deterministic partner per request from J138.
- Repeated worlds across requests sharing the same untyped pair swap; no generalization claims.
- Same-hub exchanges leave the untyped pair multiset unchanged (no-ops) and are excluded from changed-world defense credit.
