# J115 Spelling Order (Choose First Probe from Local Spelling Evidence)

Sorts J106 precomputed depth-2 latent plans per request by `(-spelling_score, length, action_tuple, state_id)` using suffix lengths 1, 2, 3 collected from the 120 local familiar vocabulary words only (`system.estimate_local`). Uses conservative J111 `InverseCheckedLookup` (always verify, no J114 skips).

## Startup (Separate from Query Calls)
- `startup_lookups` (local hub bags): `240`
- `startup_local_estimate_calls` (local vocab suffix index): `120`
- Familiar words per inferred state: `{'0': 40, '1': 40, '2': 40}`

## Clean Benchmark (330 J111 external queries)
| Arm | Total | Correct | Abstain | Wrong | Reader | Verify | Total calls | Max/req | Ties | Facts | Bad inter | Visuals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| clean_spelling_order | 330 | 240 | 90 | 0 | 557 | 323 | 880 | 5 | 46 | 323 | 0 | True |

- Exact answer match vs J111 / J114: `True` / `True`
- Exact emitted fact match vs J114 (count vs J111): `True` (`True`)
- Text / tile digest match vs J111: `True` / `True`
- Clean total calls: J115 `880` vs J111 `939` (delta `-59`) vs J114 `939` (delta `-59`)
- Direct clean (220): J115 `472` vs J111 `479` (gains/regs `22`/`15`) vs J114 `562` (gains/regs `91`/`1`)
- Two-hop clean (110): J115 `408` vs J111 `460` (gains/regs `52`/`0`) vs J114 `377` (gains/regs `0`/`31`)

## Gates
- `exact_match_j111_j114`: `True`
- `no_bad_fact`: `True`
- `visuals_complete_ordered`: `True`
- `total_calls_le_909`: `True`
- `max_calls_per_request_le_5`: `True`
- `passed`: `True`

## Disclosure
Fixed 4-action hub-and-leaf topology with reciprocal one-to-one prefiltered J100 anonymous evidence (83 bidirectional links / 166 directed keys) and a local suffix spelling prior (suffix lengths 1, 2, 3) fitted only on the 120 familiar local vocabulary words. Tests 330 clean external queries only; no unseen performance or corruption claim.
