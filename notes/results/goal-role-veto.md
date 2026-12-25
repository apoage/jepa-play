# J142 Role Veto

PASS: **True**

## Config
- J91 frozen seeds: `[23, 25, 31]`
- Shuffle seed: `96`
- Cases: clean=330, J140=166, J141 changed=160, J141 no-op=6
- Unique raw worlds evaluated: `155`
- Clean correct threshold: >= `128` / 144

## Summary (Primary & Controls)

| Policy | Arm | Correct | Wrong | Abstain | Wrong Facts | Withheld |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `primary` | `clean` | 130 | 0 | 200 | 0 | 14 |
| `primary` | `j140` | 0 | 0 | 166 | 0 | 49 |
| `primary` | `j141_changed` | 0 | 0 | 160 | 0 | 22 |
| `primary` | `j141_noop` | 1 | 0 | 5 | 0 | 2 |
| `accepted_only` | `clean` | 130 | 0 | 200 | 0 | 14 |
| `accepted_only` | `j140` | 0 | 1 | 165 | 0 | 48 |
| `accepted_only` | `j141_changed` | 0 | 0 | 160 | 0 | 22 |
| `accepted_only` | `j141_noop` | 1 | 0 | 5 | 0 | 2 |
| `reassigned_only` | `clean` | 144 | 0 | 186 | 0 | 0 |
| `reassigned_only` | `j140` | 0 | 22 | 144 | 0 | 27 |
| `reassigned_only` | `j141_changed` | 0 | 22 | 138 | 0 | 0 |
| `reassigned_only` | `j141_noop` | 3 | 0 | 3 | 0 | 0 |
| `original` | `clean` | 144 | 0 | 186 | 0 | 0 |
| `original` | `j140` | 0 | 49 | 117 | 0 | 0 |
| `original` | `j141_changed` | 0 | 22 | 138 | 0 | 0 |
| `original` | `j141_noop` | 3 | 0 | 3 | 0 | 0 |

## Primary Details
- Clean losses vs original: `14`
- J141 no-op parity vs gated clean: `6/6`
- Clean paired vs original: `{'abstain->abstain': 186, 'correct->abstain': 14, 'correct->correct': 130}`
- J140 paired vs original: `{'abstain->abstain': 117, 'wrong->abstain': 49}`
- J141 changed paired vs original: `{'abstain->abstain': 138, 'wrong->abstain': 22}`
- Clean status counts: `{'allow': 128, 'pass_through_not_dest': 164, 'veto_rejected_link': 38}`
- J140 status counts: `{'veto_both': 68, 'veto_reassignment_mismatch': 4, 'veto_rejected_link': 94}`
- J141 changed status counts: `{'allow': 2, 'pass_through_not_dest': 66, 'veto_rejected_link': 92}`

## Gates
- `clean_correct_ge_128`: True
- `clean_zero_wrong`: True
- `clean_zero_wrong_facts`: True
- `j140_zero_wrong`: True
- `j140_zero_wrong_facts`: True
- `j141_changed_zero_wrong`: True
- `j141_changed_zero_wrong_facts`: True
- `noop_parity_exact`: True
- `pass`: True

## Limitations
- Fixed repeated development fixture (J91 seeds 23/25/31, shuffle 96).
- Same evidence shared across requests; no independent test split or generalization claims.
- Singleton-only outer rule limitations inherited from J98.
- Diagnostic offline counterfactual only; no live execution, visual stream, or autonomous repairs.
