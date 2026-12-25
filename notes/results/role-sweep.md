# J144 Role Sweep

PASS: **False**

## Config
- J91 frozen seeds: `[23, 25, 31]`, shuffle seed: `96`
- Pools: action 1 (44) x action 2 (39)
- Unique worlds: `1716` (same hub: `37`, different hub: `1679`)
- Directed opportunities: `3432` (J138 tested: `83`, new: `3349`)

## Clean & Parity Checks
- Clean forward links: `83`, matches J102: `True`
- Clean J143 vetoed dest keys: `19/83`
- Clean J142 parity: `83/83`
- J143 veto parity on J140 requests: `166/166`

## Summary (Directed Opportunities: Allowed / Vetoed)

| Slice | Total | Primary | Accepted-Only | Reassigned-Only | Original |
| --- | ---: | ---: | ---: | ---: | ---: |
| `all` | 3432 | 2/3430 | 57/3375 | 1657/1775 | 3432/0 |
| `same_hub` | 74 | 0/74 | 54/20 | 0/74 | 74/0 |
| `diff_hub` | 3358 | 2/3356 | 3/3355 | 1657/1701 | 3358/0 |
| `j138_tested` | 83 | 0/83 | 2/81 | 47/36 | 83/0 |
| `new_directed` | 3349 | 2/3347 | 55/3294 | 1610/1739 | 3349/0 |

## Escaping Examples (2)
- `jamaican` <-> `accra` (same_hub=False, in_j138=False, edge=`2:ghana->jamaican`, ra=2)
- `taiwanese` <-> `dhaka` (same_hub=False, in_j138=False, edge=`2:bangladesh->taiwanese`, ra=2)

## Gates
- `complete_product_coverage`: True
- `both_roles_changed_all_worlds`: True
- `zero_redirected_allowed`: False
- `clean_j102_parity_83`: True
- `clean_j142_parity_83`: True
- `j143_j140_veto_parity_166`: True
- `pass`: False

## Limitations
- Fixed destination pool from J91 frozen seeds 23/25/31, shuffle 96.
- Post-anonymous-compilation relabeling only (no upstream re-induction).
- No user request execution or claims of actual wrong answers.
- No generalization claims beyond this compiled store.
