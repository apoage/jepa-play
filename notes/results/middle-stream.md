# J124 Middle Stream Integration

Status: **PASS**

## Summary
- Clean external requests: 330
- Clean middle checks: 63 (incomplete: 6)
- Clean physical calls: 2906 (non-guard: 2780, guard: 126, limit <= 2910)
- Clean visuals all ok: True
- Middle faults: 126 (flagged: 126, abstention+missing tile: 126)
- Fault followup calls: 0, facts emitted: 0
- J122 exact parity: True
- J123 exact guard parity: True

## Gates
- `j122_clean_parity`: True
- `clean_visuals_all_ok`: True
- `clean_no_false_conflicts`: True
- `exact_clean_middle_checks_63`: True
- `clean_middle_incomplete_6`: True
- `clean_total_physical_calls_le_2910`: True
- `fault_count_126`: True
- `fault_all_flagged_126`: True
- `fault_all_abstention_and_visual`: True
- `fault_zero_followup_and_facts`: True
- `j123_exact_guard_parity`: True
- `passed`: True

## Limitations
- Fixed topology with four actions and three roles. Each intermediate has two competing roles.
- Prefiltered J100 83-link anonymous store with checked-evidence.
- Single partner injected per fault action; no multi-partner fan-out.
- Does not test replacement/overwrite attacks or unsupported-role additions.
- No final answer role guard.
