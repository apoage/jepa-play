# J123 Middle Conflict Preflight

Status: **PASS**

## Summary
- Clean external requests replayed via J122: 330
- Selected clean two-hop requests (incl. partial): 63 (partial: 6)
- Clean incremental extra calls: 126 (limit <= 126)
- Fault cases (one fresh reciprocal addition per differently owned action): 126
- Fault incremental extra calls: 315 (max per fault: 3, limit <= 3)
- Unguarded J122 baseline silent completed answers: 114 (partial: 12)
- J122 clean replay parity: True

## Gates
- `exact_selected_63`: True
- `clean_all_allow`: True
- `clean_extra_calls_le_126`: True
- `fault_all_flagged`: True
- `fault_max_extra_calls_le_3`: True
- `baseline_silent_answers_ge_1`: True
- `endpoints_unchanged_all`: True
- `j122_clean_parity`: True
- `passed`: True

## Limitations
- Fixed topology with four actions and three roles. Each intermediate has two competing roles.
- Prefiltered J100 83-link anonymous store with checked-evidence.
- Single partner injected per fault action; no multi-partner fan-out.
- Does not test replacement/overwrite attacks or unsupported-role additions.
- Preflight decision experiment only; not integrated into async streaming.
