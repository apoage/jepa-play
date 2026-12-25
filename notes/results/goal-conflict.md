# J118 Goal Conflict (Checking All Owners vs First Verified Hit)

Goal-stage only test on all 165 distinct J107 external exemplars (deduplicated by `nav.key`) and one reciprocal addition per supported exemplar and conflicting action. Each addition uses the first eligible active partner in normalized spelling order and preserves all clean links.

## Clean Summary (165 Distinct Exemplars)
| Metric | Value |
|---|---:|
| Supported | 129 |
| Missing | 36 |
| False conflicts | 0 |
| Same-owner multi-hits (`all_owners`) | 37 |
| `first_hit` calls (max) | 474 (5) |
| `all_owners` calls (max) | 826 (6) |
| J116 parity | `{'compared': True, 'checked': 165, 'exact_parity': True, 'mismatches': 0}` |

## Fault Summary (Conflicting Reciprocal Additions)
| Metric | Value |
|---|---:|
| Total fault worlds | 341 |
| `all_owners` flagged & abstained | 341 / 341 |
| `all_owners` missed / wrong | 0 / 0 |
| `first_hit` silently wrong | 70 |
| `first_hit` calls (max) | 785 (4) |
| `all_owners` calls (max) | 2120 (7) |

## Gates
- `clean_exact_parity_all_165`: `True`
- `all_faults_flagged_and_abstained`: `True`
- `first_hit_accepts_wrong_owner_ge_1`: `True`
- `max_calls_le_8`: `True`
- `passed`: `True`

## Disclosure
Fixed 4-action hub-and-leaf topology with closed prefiltered J100 anonymous evidence (83 bidirectional links / 166 directed keys). Goal-stage only (no source, answer, or visual claims). Checking all owners catches conflicting reciprocal additions that leave clean links intact, but cannot catch replacements that leave only one owner or guarantee correctness on unsupported goals.
