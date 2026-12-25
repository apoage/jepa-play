# J133 example-menu

Status: **PASS**

## Metrics
- Cooperative menu: correct 168/330 (+24 vs J131 144, J132 161), wrong answers 0, wrong facts 0, direct recovered 20, two-hop recovered 4, callbacks 46 (yield 0.5217), menu positions {'0': 27, '1': 19, 'none': 0}, witness calls 227, total spy calls 3978 (goal 1711, local_goal 221, factual 2267)
- Always-first control: correct 149/330, wrong answers 5, wrong facts 0, callbacks 46, total spy calls 3972
- No-reply control: correct 144/330, callbacks 46, total spy calls 3426
- Empty-store control: correct 0/330, callbacks 0, total spy calls 2640
- Non-unknown J131 parity: 258/258 checked, 0 mismatches, 0 callbacks on non-unknown
- Reason transitions (cooperative menu): {'answered->answered': 144, 'evidence_withheld->evidence_withheld': 48, 'ordinary_missing->ordinary_missing': 66, 'unknown_goal->answered': 24, 'unknown_goal->evidence_withheld': 26, 'unknown_goal->ordinary_missing': 22}
- JSON size: 376696 bytes

## Gates
- `at_least_20_additional_correct_vs_j131`: PASS
- `strictly_more_than_j132`: PASS
- `strictly_more_than_always_first`: PASS
- `callbacks_le_46`: PASS
- `zero_wrong_answers_or_facts_cooperative`: PASS
- `no_extra_answers_on_no_reply`: PASS
- `no_empty_store_callbacks`: PASS
- `complete_ordered_visuals`: PASS
- `unchanged_258_non_unknown_j131`: PASS

## Limitations
- Fixed topology and prefiltered J102 factual evidence.
- Cooperative choice supplies goal information; no autonomous inference claim.
- No generalization or unseen-entity claims.
- Buffering holds back partial outputs until decision; no latency claim.
