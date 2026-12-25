# J60: Offline Proof and Visual Abstention with Missing Input

## Summary

- Gate: **PASS**
- Seed: `3`, query seed offset: `+9000` (36 stratified graphs, 72 paired left/right trials per condition)
- Renderer: `LatentVisualRenderer(latent_dim=16, size=48, seed=25)`
- Offline full exact outcomes: `72/72` (supports=`24`, conflicts=`16`, unproven=`32`)
- Full vs connected mismatches (decisions/readouts): `0`
- Offline erased abstentions: `72/72` UNPROVEN, path readouts=`0`
- Connected store calls in offline modes: `0`
- Prompt scans (offline full / erased): `297` (`2184` rows scanned) / `72` (`378` rows scanned)
- Atomic edges (full / erased): `261/261` / `189/189`
- Segments paired: `184` (`112` full + `72` erased), tiles=`184`, distinct digests=`48`
- Initial-state fallback digest (all erased tiles): `251873dafbdcc01f`

## Gate Checks

| Check | Pass |
| --- | --- |
| `full_exact_72_of_72` | True |
| `full_counts_16_conflict_24_support_32_unproven` | True |
| `full_matches_connected_decisions_and_readouts` | True |
| `erased_72_of_72_unproven` | True |
| `erased_zero_path_readouts` | True |
| `zero_connected_calls_offline` | True |
| `perfect_atomic_edges_supplied` | True |
| `erasure_audit_passed` | True |
| `stable_6_of_6` | True |
| `leakage_passed` | True |
| `finite_and_zero_ties` | True |
| `paired_once_by_id` | True |
| `expected_184_segments` | True |
| `replay_byte_identical` | True |
| `erased_all_initial_tile` | True |

## Reproduce & Demo

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.context_proof --data-root .data --checkpoint-root .checkpoints --demo-dir .data/context-proof
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_context_proof.py tests/test_proof_stream.py
```

## Limitations

- Fixed synthetic two-route topology, reused J08 checkpoint (seed 3).
- Explicit template text, BFS search, and external goal selector.
- Explicit in-question clauses scanned linearly via local adapter; no internalized facts, throughput, or speedup claim.
- Erased condition uses the J59 initial-state fallback tile because no first step occurs.
