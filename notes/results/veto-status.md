# J130 veto-status

Status: **FAIL**

## Metrics
- J129 parity mismatches: clean 0, swap 0
- Clean reasons: {'answered': 144, 'evidence_withheld': 48, 'ordinary_missing': 66, 'unknown_goal': 72, 'conflict': 0}
- Swap reasons: {'answered': 0, 'evidence_withheld': 190, 'ordinary_missing': 0, 'unknown_goal': 0, 'conflict': 0}
- Lost clean completions withheld: 46/46
- Originally unanswered clean ordinary missing: 66/140
- Answered flagged: 0
- Max extra presence calls per request: 2
- Physical costs (non-diagnostic vs diagnostic presence): clean 3199 / 194, swap 1868 / 227
- Swap by path kind: {'direct': {'evidence_withheld': 133}, 'two_hop': {'evidence_withheld': 57}, 'other': {}}
- Lost clean by path kind: {'direct': {'evidence_withheld': 25}, 'two_hop': {'evidence_withheld': 21}, 'other': {}}
- Confusion vs J126 clean: {'ans_to_answered': 144, 'noans_to_unknown_goal': 72, 'noans_to_ordinary_missing': 66, 'ans_to_evidence_withheld': 46, 'noans_to_evidence_withheld': 2}
- JSON size: 76691 bytes

## Interpreting the failed gate

The 120 threshold was unreachable with separate unknown-goal reporting. Of the 140 originally unanswered requests, 72 had no recognized goal and received no diagnostic reads. Of the remaining 68, 66 had missing evidence and two encountered a filtered link. The original gate remains failed.

## Gates
- `exact_j129_parity`: PASS
- `all_190_swaps_withheld`: PASS
- `all_46_lost_clean_withheld`: PASS
- `zero_answered_flagged`: PASS
- `clean_unanswered_ordinary_ge_120`: FAIL
- `max_extra_presence_calls_le_2`: PASS

## Limitations
- Fixed topology; prefiltered evidence; single partner per live request.
- No unseen-entity or shrinking-pool claims.
- evidence_withheld indicates uncertainty (clean links can also fail), never proof of corruption.
- Decision experiment only; no changed streaming claim.
