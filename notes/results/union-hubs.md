# J146-union-hubs

PASS: **True**

## Config
- J91 frozen seeds: `[23, 25, 31]`, shuffle seed: `96`
- Sweep: `1716` unique worlds, `3432` directed opportunities
- Nearest-hub cache: entries=`1`, hits=`1715`, invariant=`True`
- J144 primary control parity: `3432/3432`

## Sweep Comparison (Directed Opportunities)
| Guard | Allowed | Vetoed |
| --- | ---: | ---: |
| J143 alone | 2 | 3430 |
| Union-only | 74 | 3358 |
| Combined (J143 + union) | 0 | 3432 |

## J145 Intervention Checks
| Target | Partner | J143 Allowed | Union Allowed | Combined Allowed | Union Status | Incoming Hub | Nearest Hub | Nearest Score | Runner-Up Hub | Runner-Up Score |
| --- | --- | --- | --- | --- | --- | --- | --- | ---: | --- | ---: |
| `jamaican` | `accra` | True | False | False | `mismatch` | `ghana` | `jamaica` | 0.299986 | `ghana` | 0.103083 |
| `taiwanese` | `dhaka` | True | False | False | `mismatch` | `bangladesh` | `taiwan` | 0.279896 | `bangladesh` | 0.085972 |

## Live Combined Guard Runs (Cold, No Reply)
| Arm | Total | Correct | Wrong | Abstain | Wrong Facts | Vetoed | Conflicts | Callbacks | Role Checks | Raw Reads | Membership Checks | Visuals OK |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `j143_clean` | 330 | 130 | 0 | 200 | 0 | 38 | 0 | 46 | 330 | 1300 | 1300 | True |
| `j145_clean` | 220 | 128 | 0 | 92 | 0 | 0 | 0 | 0 | 220 | 1100 | 1100 | True |
| `j145_corrupt` | 220 | 0 | 0 | 220 | 0 | 220 | 0 | 0 | 220 | 0 | 0 | True |

## Clean Losses vs Prior Guards
- J143 clean: `130` vs J143 ref `130` (loss=`0`)
- J145 clean: `128` vs J145 ref `128` (loss=`0`)

## Surviving Examples
- J143 alone: `2`
- Union-only: `74`
- Combined: `0`

## Gates
- `complete_product`: True
- `j144_primary_control_parity`: True
- `clean_j102_parity_83`: True
- `cache_invariant`: True
- `j145_originals_allowed_both`: True
- `zero_combined_redirected_allowed`: True
- `j143_clean_correct_ge_128`: True
- `j145_clean_correct_ge_120`: True
- `zero_wrong_answers_all_live`: True
- `zero_wrong_facts_all_live`: True
- `exact_request_coverage`: True
- `complete_ordered_visuals`: True
- `pass`: True

## Disclosures
- Fixed compiled pool from J91 frozen seeds 23/25/31, shuffle 96.
- Repeated sources across both J145 targets and source types (55 external atlas triples).
- Selection on known failures: J145 tests the two J144 escaping (target, partner) pairs.
- No upstream re-induction or generalization claims beyond this compiled store.
