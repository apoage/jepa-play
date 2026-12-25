# J114 Long First (Bound Recovery Cost with Long-First Plans and Post-Accept Skip)

Sorts precomputed depth-2 latent plans by `(-length, action_tuple, state_id)` for EVERY query. Wraps the opaque J100 lookup in `LongFirstCheckedLookup`: runs J113 until `third_accept` proves a reverse-only fault, then reads subsequent keys directly without checking them for that request only (never skips after `third_refuse`). Control runs the same long-first order with always-verify (`ThirdReadCheckedLookup`, no skip).

## Clean Benchmark (330 J111 external queries)
| Arm | Total | Correct | Abstain | Wrong | Reader | Verify | Third | Skip | Total calls | Facts | Bad inter | Visuals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| clean_long_first | 330 | 240 | 90 | 0 | 616 | 323 | 0 | 0 | 939 | 323 | 0 | True |

- Exact answer match vs J111 clean: `True` (mismatches: `0`)
- Text digest match vs J111 clean: `True` (diffs: `0`)
- Tile digest match vs J111 clean: `True` (diffs: `0`)
- Clean total calls: `939` vs J111 `939` (delta: `0`, budget `<= 939`)
- Direct clean (220): J114 `562` vs J111 `479` (delta: `83`, regressions: `83`)
- Two-hop clean (110): J114 `377` vs J111 `460` (delta: `-83`, regressions: `0`)

## Stress Benchmark (296 single-key cyclic faults across 74 two-hop paths)
| Arm / Kind | Total | Correct | Abstain | Wrong | Bad inter | Reader | Verify | Third | Skip | Total calls | Facts | Visuals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| primary (skip) all | 296 | 148 | 148 | 0 | 0 | 592 | 444 | 296 | 74 | 1332 | 370 | True |
| primary hop1_fwd | 74 | 0 | 74 | 0 | 0 | 148 | 74 | 74 | 0 | 296 | 0 | True |
| primary hop1_back | 74 | 74 | 0 | 0 | 0 | 148 | 74 | 74 | 74 | 296 | 148 | True |
| primary hop2_fwd | 74 | 0 | 74 | 0 | 0 | 148 | 148 | 74 | 0 | 370 | 74 | True |
| primary hop2_back | 74 | 74 | 0 | 0 | 0 | 148 | 148 | 74 | 0 | 370 | 148 | True |
| control (always verify) all | 296 | 148 | 148 | 0 | 0 | 592 | 518 | 296 | 0 | 1406 | 370 | True |
| control hop1_fwd | 74 | 0 | 74 | 0 | 0 | 148 | 74 | 74 | 0 | 296 | 0 | True |
| control hop1_back | 74 | 74 | 0 | 0 | 0 | 148 | 148 | 74 | 0 | 370 | 148 | True |
| control hop2_fwd | 74 | 0 | 74 | 0 | 0 | 148 | 148 | 74 | 0 | 370 | 74 | True |
| control hop2_back | 74 | 74 | 0 | 0 | 0 | 148 | 148 | 74 | 0 | 370 | 148 | True |

- Stress total calls: primary `1332`, control `1406`, J112 `1184`, J113 `1628`
- Max extra calls per faulty path vs J112: `1` (over +1: `0`)
- Matches J113 stress answers/facts mismatches: `0` / `0`
- Control vs primary answers/facts mismatches: `0` / `0`

## Two-Fault Counterexample (After Skip)
- Two simultaneous faults across hops: Fault 1 is reverse-only on hop 1 (b(y)=z != x with clean a(z)=w != y), triggering third_accept and skipping subsequent checks. Fault 2 corrupts hop 2 forward (a(y)=t_bad); because checks are skipped, t_bad is returned unchecked.
- Clean expected hop1/hop2: `y` / `t_clean`, returned: `y` / `t_bad`, accepted wrong after skip: `True`

## Gates
- `exact_match_j111_clean`: `True`
- `match_j113_stress_answers_and_facts`: `True`
- `no_bad_fact`: `True`
- `at_most_one_extra_call_per_faulty_path`: `True`
- `strictly_fewer_stress_calls_than_control`: `True`
- `control_matches_stress_answers_and_facts`: `True`
- `visuals_complete_ordered_all`: `True`
- `passed`: `True`

## Disclosure
Fixed 4-action hub-and-leaf topology with reciprocal one-to-one prefiltered J100 anonymous evidence (83 bidirectional links / 166 directed keys). Tests 330 clean external queries and 74 two-hop paths under single directed key corruption ONLY; two simultaneous faults after a skip can return an unchecked wrong value. Not integrated in demo and not recommended for arbitrary stores.
