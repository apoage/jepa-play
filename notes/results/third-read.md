# J113 Third Read (Resolve Reverse Disagreement Under a Single Bad Value)

Recomputes J112's 74 clean two-hop paths and 296 single-key cyclic corruption worlds, wrapping the opaque J100 lookup in `ThirdReadCheckedLookup` (on reverse mismatch `b(y)=z != x`, ask `a(z)` once; accept `y` iff `a(z)` exists and `a(z) != y`).

## Clean Benchmark (74 two-hop paths)
| Arm | Total | Correct | Abstain | Wrong | Reader | Verify | Third | Total calls | Facts | Bad inter | Visuals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| clean_third | 74 | 74 | 0 | 0 | 222 | 148 | 0 | 370 | 148 | 0 | True |

- Exact answer match vs J112 clean: `True` (mismatches: `0`)
- Text digest match vs J112 clean: `True` (diffs: `0`)
- Tile digest match vs J112 clean: `True` (diffs: `0`)
- Call count match vs J112 clean: `True` (diffs: `0`)

## Stress Benchmark (296 single-key cyclic faults across 74 paths)
| Kind | Total | Correct | Abstain | Wrong | Bad inter | Reader | Verify | Third | Total calls | Facts | Visuals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| all | 296 | 148 | 148 | 0 | 0 | 814 | 518 | 296 | 1628 | 370 | True |
| hop1_fwd | 74 | 0 | 74 | 0 | 0 | 148 | 74 | 74 | 296 | 0 | True |
| hop1_back | 74 | 74 | 0 | 0 | 0 | 222 | 148 | 74 | 444 | 148 | True |
| hop2_fwd | 74 | 0 | 74 | 0 | 0 | 222 | 148 | 74 | 444 | 74 | True |
| hop2_back | 74 | 74 | 0 | 0 | 0 | 222 | 148 | 74 | 444 | 148 | True |

- J112 stress total calls: `1184`, J113: `1628` (delta: `444`, exact +1/path: `False`)

Every disagreement required one additional check. On 74 first-hop reverse faults, recovery also required reading and verifying the second hop. Those cases cost three extra calls each. The remaining 222 cost one each.

## Two-Fault Counterexample
- Two simultaneous faults: a(x) corrupted to wrong y2, and b(y2) corrupted to q where clean a(q)=r != y2. Third read sees a(q)!=y2 and wrongly accepts y2.
- Clean expected: `y`, returned: `y2`, accepted wrong value: `True`

## Gates
- `exact_match_j112_clean`: `True`
- `back_all_148_correct_both_facts`: `True`
- `fwd_all_148_abstain_safe_prefix`: `True`
- `no_bad_answer_or_intermediate`: `True`
- `visuals_complete_ordered_all`: `True`
- `one_extra_call_per_faulty_path`: `False`
- `passed`: `False`

## Disclosure
Fixed 4-action hub-and-leaf topology with reciprocal one-to-one prefiltered J100 anonymous evidence (83 bidirectional links / 166 directed keys). Tests 74 two-hop paths under single directed key corruption ONLY; two simultaneous faults can fool the third-read rule. Not integrated in demo and not recommended for arbitrary stores.
