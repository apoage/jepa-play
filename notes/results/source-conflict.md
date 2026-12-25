# J121 Source Conflict

Isolates the source stage after a clean verified goal (identified live via J119 `owner_stop` and frozen per request).
Compares J120 `first_plan` probing vs J119 `source_owner_stop` across all 258 clean supported-goal requests and fresh J118-style reciprocal source fault worlds.

## Config

- Seeds: [23, 25, 31], shuffle seed: 96, depth: 2
- Local probes: 240, local estimate calls: 120
- Store stats: {'total_decisions': 89, 'accepted_decisions': 83, 'refused_decisions': 6, 'missing_inverse': 0, 'conflict_count': 0, 'conflicts': [], 'compiled_entries': 166, 'compiled_forward_links': 83, 'compiled_inverse_links': 83, 'active_spellings': 129}

## Results

| Metric | Clean | Fault |
| --- | ---: | ---: |
| Cases | 258 | 536 |
| Supported sources (clean) | 202 | — |
| Usable sources (clean) | 196 | — |
| Unplanned supported sources (clean) | 6 | — |
| Clean false conflicts | 0 | — |
| Fault goals unchanged | — | 536 / 536 |
| Faults flagged & abstained (guarded) | — | 536 / 536 |
| Non-plan-only faults | — | 334 (flagged: 334) |
| First-plan missed conflicts | — | 536 |
| First-plan silently wrong owner | — | 60 |
| Source calls: `first_plan` | 570 | 1176 |
| Source calls: `source_owner_stop` | 1170 | 2624 |
| Max calls/case: `source_owner_stop` | 5 | 6 |

## J120 Comparison

- Compared: `True`, checked: `258`, exact parity: `True`, mismatches: `0`

## Gates

- `clean_count_258`: `True`
- `j120_clean_usable_source_parity`: `True`
- `zero_clean_false_conflicts`: `True`
- `all_fault_goals_unchanged`: `True`
- `all_faults_flagged_and_abstained`: `True`
- `baseline_silently_wrong_owner_at_least_once`: `True`
- `guarded_max_calls_le_8`: `True`
- `passed`: `True`

## Limitations

- **Fixed topology**: single 4-action hub-and-leaf latent graph from J91.
- **Prefiltered evidence**: anonymous store compiled from J98 `checked-evidence.json`.
- **Single partner per fault action**: only the lexicographically first active eligible spelling (excluding source and exemplar) is used per `(request, fault_action)`.
- **Replacement & unsupported sources**: does not test overwriting clean slots or adding links to unsupported sources.
- **Source stage only**: no execution, answer, or visual stream claim.
