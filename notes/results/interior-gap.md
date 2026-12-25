# J61: Offline Abstention with Endpoints Still Present (Interior Gap)

## Summary

- Overall gate: **PASS**
- Seeds: `[3, 4]`, query seed offset: `+10000` (36 stratified graphs, 2 goals, 4 conditions = 288 trials/seed)
- Renderer: `LatentVisualRenderer(latent_dim=16, size=48, seed=25)`

| Seed | Exact | Intact (S/C/U) | Single cuts (S/C/U) | Hidden-conflict endorsements | Double cut (U, nonzero readouts) | Segments | Passed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 288/288 | 24/16/32 | 48/0/96 | 16 | 72 (72) | 376 | True |
| 4 | 288/288 | 24/16/32 | 48/0/96 | 16 | 72 (72) | 376 | True |

## Prompt Truth vs Hidden Conflict

Per seed, eight conflicting graphs each produced two prompts with one link removed. Each of these 16 prompts was tested in both directions. The navigator supported the surviving direction 16 times and abstained on the opposite direction 16 times. It flagged no conflicts in these 32 trials. The answers agree with the visible evidence, but they give no warning about the missing contrary evidence.

## Gate Checks

| Check | Seed 3 | Seed 4 |
| --- | --- | --- |
| `exact_288_of_288` | True | True |
| `intact_16_conflict_24_support` | True | True |
| `single_cuts_48_support_16_hidden_conflict_96_unproven` | True | True |
| `double_cut_72_unproven_nonzero_readouts` | True | True |
| `zero_connected_calls_offline` | True | True |
| `perfect_atomic_edges` | True | True |
| `cut_integrity_passed` | True | True |
| `stable_6_of_6` | True | True |
| `finite_and_zero_ties` | True | True |
| `paired_once_by_id` | True | True |
| `replay_byte_identical` | True | True |
| `no_initial_state_fallback` | True | True |
| `leakage_passed` | True | True |

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.interior_gap --data-root .data --checkpoint-root .checkpoints
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_interior_gap.py tests/test_context_proof.py
```

## Limitations

- Fixed synthetic two-route topology, reused J08 checkpoints (seeds 3 and 4).
- Explicit template text, BFS search, and external goal selector.
- No general missing-fact detection: the navigator reasons only over supplied prompt edges.
