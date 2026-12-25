# J59: Proof Stream (Visual Expression from Proof States)

## Summary

- Gate: **PASS**
- Seed: `3`, query seed offset: `+8000` (36 stratified graphs, 72 paired left/right trials)
- Renderer: `LatentVisualRenderer(latent_dim=16, size=48, seed=25)`
- Exact outcomes: `72/72` (supports=`24`, conflicts=`16`, unproven=`32`)
- Reference mismatches (decisions/calls/readouts): `0`
- Atomic edges: `261/261` (ties=`0`)
- Segments paired: `112` text / `112` tiles (`40` distinct digests)
- Byte-identical sync replay: `True`

Replay compares the same latent snapshots within one run. Separate GPU fits can produce different tile digests. The first two runs differed on 3 of 112 tiles and agreed on every answer.

## Gate Checks

| Check | Pass |
| --- | --- |
| `exact_72_of_72` | True |
| `counts_16_conflict_24_support_32_unproven` | True |
| `identical_to_reference` | True |
| `perfect_atomic_edges` | True |
| `stable_6_of_6` | True |
| `leakage_passed` | True |
| `finite_and_zero_ties` | True |
| `paired_once_by_id` | True |
| `expected_112_segments` | True |
| `replay_byte_identical` | True |
| `distinct_digests_ge_3` | True |

## Reproduce & Demo

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.proof_stream --data-root .data --checkpoint-root .checkpoints --demo-dir .data/proof-stream
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_proof_stream.py tests/test_resume_audit.py
```

## Limitations

- Fixed synthetic two-route topology, reused J08 checkpoint (seed 3).
- Explicit template text, BFS search, and external goal selector.
- Private store connected; no throughput or generalization claim.
