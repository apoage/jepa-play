# J138 Goal Swap

Guard PASS: **False**

## Config
- J91 frozen seeds: [23, 25, 31]
- J133 shuffle seed: 96
- Hub actions: [1, 2], leaf inverses: [0, 3]
- Clean requests: 330 (J107 primary_clean external, no reply)
- Active leaves: 83, eligible fault requests: 166

## Clean Arm (330 external, no reply)
- Parity vs J133 `no_reply_cases`: 330/330
- Correct: 144, Wrong answers: 0, Wrong facts: 0
- Abstentions: 186, Callbacks: 46, Visuals complete & ordered: True

## Fault Arm (Reciprocal cross-role goal-lookup relabel)
- Eligible: 166, Invariants all OK: True
- Correct: 0, Wrong answers: 49, Wrong facts: 0
- Abstentions: 117, Callbacks: 0, Visuals complete & ordered: True
- Transitions (clean->fault): `{'abstain->abstain': 64, 'abstain->wrong': 13, 'correct->abstain': 53, 'correct->wrong': 36}`

## Gates
- `j102_clean_links_match`: True
- `clean_parity_330`: True
- `clean_correct_144`: True
- `visuals_complete_ordered_clean`: True
- `visuals_complete_ordered_fault`: True
- `invariants_all_ok`: True
- `zero_silent_wrong_answers`: False
- `zero_wrong_facts_on_faults`: True
- `guard_pass`: False

## Redirected Answer Examples
- qid=240 source=`Afghanistan` exemplar=`Tirana` partner=`Albanian` expected=`Kabul` clean=`Kabul` fault=`Afghan` wrong_facts=0
- qid=241 source=`Afghanistan` exemplar=`Albanian` partner=`Abuja` expected=`Afghan` clean=`Afghan` fault=`Kabul` wrong_facts=0
- qid=264 source=`Armenia` exemplar=`Baku` partner=`Afghan` expected=`Yerevan` clean=`None` fault=`Armenian` wrong_facts=0
- qid=270 source=`Azerbaijan` exemplar=`Dhaka` partner=`Afghan` expected=`Baku` clean=`Baku` fault=`Azerbaijani` wrong_facts=0
- qid=271 source=`Azerbaijan` exemplar=`Bangladeshi` partner=`Abuja` expected=`Azerbaijani` clean=`Azerbaijani` fault=`Baku` wrong_facts=0

## Limitations
- Isolated goal-index corruption injected after compilation via bijective relabeling.
- No claim about shared rebuild or joint corruption of factual store.
- Fixed fixture (J91 seeds 23/25/31, J133 shuffle 96) and one deterministic partner per request.
