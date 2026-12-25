# J131 reason-stream

Status: **PASS**

## Metrics
- Clean reasons: {'answered': 144, 'evidence_withheld': 48, 'ordinary_missing': 66, 'unknown_goal': 72, 'conflict': 0}
- Swap reasons: {'answered': 0, 'evidence_withheld': 190, 'ordinary_missing': 0, 'unknown_goal': 0, 'conflict': 0}
- Clean vs J129/J130: {'reason_mismatches': 0, 'trace_mismatches': 0, 'answered_mismatches': 0, 'extra_read_cases': 0}
- Swap vs J129/J130: {'reason_mismatches': 0, 'trace_mismatches': 0, 'answered_mismatches': 0, 'extra_read_cases': 0}
- Clean answered unchanged: 144/144 (mismatches 0)
- Unanswered bad stream: 0
- Wrong answers / wrong facts: 0 / 0
- Physical spy calls (clean): total 3199 (goal 1490, factual 1709)
- Physical spy calls (swap): total 1868 (goal 883, factual 985)
- Compilation/tombstone cost (separate from physical calls): clean {'accepted_entries': 128, 'tombstone_entries': 38, 'total_entries': 166} (3457 pairs scored); swap 7838 tombstones total (656830 pairs scored)
- JSON size: 79371 bytes

## Gates
- `exact_j130_reason_parity`: PASS
- `all_144_clean_successful_unchanged`: PASS
- `zero_wrong_answers_or_facts`: PASS
- `abstention_single_text_tile_no_partial`: PASS
- `no_extra_physical_reads_vs_j129`: PASS

## Limitations
- Fixed topology; prefiltered evidence; single partner per live request.
- No unseen-entity or shrinking-pool claims.
- Buffering holds back partial outputs until decision; no latency or time-to-first-text claim.
- evidence_withheld indicates uncertainty (clean links can also fail), never proof of corruption.
