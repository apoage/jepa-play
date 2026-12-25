# J93 Action-Support Bit Mask

Value-free per-normalized-name opaque action bit mask compiled from J31 accepted pairs and J92 inferred permutation.

## Mask size
- Entries: `140` (set bits: `178`, max bit width: `4`)
- Serialized JSON bytes: `1723`
- Theoretical indexed bytes (1 byte/entry): `140`

## Results (single J91 load, depth=2, identical queries)
| Arm | Local correct | Ext correct | Ext abstain | Ext wrong | Two-hop | Mask checks | Bypasses | Store calls | Hits | Misses | Returned facts | Bad inter | Visuals OK |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| clean_baseline | 240/240 | 245/330 | 85 | 0 | 74/110 | 0 | 0 | 409 | 331 | 78 | 651 | 0 | True |
| clean_filtered | 240/240 | 245/330 | 85 | 0 | 74/110 | 409 | 78 | 331 | 331 | 0 | 651 | 0 | True |
| empty_baseline | 0/0 | 0/330 | 330 | 0 | 0/110 | 0 | 0 | 323 | 0 | 323 | 0 | 0 | True |
| empty_filtered | 0/0 | 0/330 | 330 | 0 | 0/110 | 323 | 66 | 257 | 0 | 257 | 0 | 0 | True |

## Paired parity
- Clean exact match (answers, text, tile IDs & digests): `True`
- Empty exact match (answers, text, tile IDs & digests): `True`
- Baseline reproduces J92 (409 calls): `True`

## Gates
- `baseline_reproduces_j92`: `True`
- `filtered_clean_calls_le_340`: `True`
- `filtered_retains_required_correct`: `True`
- `empty_both_330_abstain_zero_facts`: `True`
- `zero_wrong_or_bad_intermediate`: `True`
- `paired_outputs_identical`: `True`
- `complete_visuals`: `True`
- `passed`: `True`

## Limits & disclosure
Value-free per-normalized-name opaque action bit mask compiled from trusted J31 accepted pairs and J92 inferred permutation only; closed vocabulary, no unseen generalization claim, no guarantee if sidecar is stale. Residual cost: mask checks and trusted evidence validation. No wall-time claim.
