# J125 Answer Conflict Decision Check

Status: **PASS**

## Summary
- Clean external requests replayed via J124: 330
- Selected completed paths (ans != None): 190 (direct: 133, two-hop: 57)
- Clean incremental extra calls: 501 (limit <= 570)
- Fault cases (one fresh reciprocal addition per differently owned action): 501
- Fault incremental extra calls: 1434 (max per fault: 4, limit <= 4)
- Unguarded J124 baseline silent answers: direct=330, two_hop=171
- Baseline unchanged across all faults: True
- J124 clean replay parity: True

## Gates
- `exact_selected_190`: True
- `clean_all_allow`: True
- `clean_extra_calls_le_570`: True
- `fault_all_flagged_and_abstain`: True
- `fault_max_extra_calls_le_4`: True
- `baseline_silent_direct_ge_1`: True
- `baseline_silent_two_hop_ge_1`: True
- `baseline_unchanged_all`: True
- `j124_clean_parity`: True
- `passed`: True

## Limitations
- Fixed topology with four actions and three roles.
- Prefiltered J100 83-link anonymous store with checked-evidence.
- Single partner injected per fault action; no multi-partner fan-out.
- Does not test replacement/overwrite attacks or unsupported-role additions.
- Decision experiment only; no claim of suppressing already streamed facts.
