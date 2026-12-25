# J132 verified-retry

Status: **FAIL**

## Metrics
- Witness retry: correct 161/330 (+17 vs J131 144), direct recovered 15, two-hop recovered 2, callbacks 46 (yield 0.3696), witness calls 227, total spy calls 3855 (goal 1699, factual 2156)
- Ask-all-unknown control: correct 161/330, callbacks 72, total spy calls 3839 (answer mismatches vs witness retry: 0)
- No-reply control: correct 144/330, callbacks 46, total spy calls 3426
- Empty-store control: correct 0/330, callbacks 0, total spy calls 2640
- Non-unknown J131 parity: 258/258 checked, 0 mismatches, 0 callbacks on non-unknown
- Reason transitions (witness retry): {'answered->answered': 144, 'evidence_withheld->evidence_withheld': 48, 'ordinary_missing->ordinary_missing': 66, 'unknown_goal->answered': 17, 'unknown_goal->evidence_withheld': 22, 'unknown_goal->ordinary_missing': 33}
- JSON size: 347878 bytes

## Gates
- `exact_answers_vs_ask_all_control`: PASS
- `at_least_20_additional_correct_vs_j131`: FAIL
- `callbacks_le_55`: PASS
- `zero_wrong_answers_or_facts`: PASS
- `no_extra_answers_on_no_reply`: PASS
- `no_empty_store_callbacks`: PASS
- `complete_ordered_visuals`: PASS
- `unchanged_258_non_unknown_j131`: PASS

## Limitations
- Fixed topology and prefiltered J102 factual evidence.
- Cooperative +2 cyclic exemplar responder fixture only; no adversarial reply claims.
- No generalization or unseen-entity claims.
- Buffering holds back partial outputs until decision; no latency claim.
