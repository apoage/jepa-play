# J66: Source Choice — Fallible Store vs Costly Verification

## Summary

- Overall gate: **PASS**
- Seeds: `[3, 4]`, query seed offset: `+15000` (36 stratified graphs, `cut_both`, 2 goals, 3 conditions = 216 trials/seed, 576 hypotheticals/seed)
- Assumed unit costs: `standard = 1`, `trusted = 5` (including misses). Uniform prior over 24 worlds.

| Seed | Primary exact | Trusted-only exact | Standard-only exact (GAPs) | Primary cost (pred / act mean) | Trusted-only cost (mean) | Primary std/tr calls | Trusted-only tr calls | Break-even P | Passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 216/216 | 216/216 | 95/216 (121 GAP) | 983 (3.333 / 4.551) | 1080 (5.000) | 188 / 159 | 216 | 3.2982 | True |
| 4 | 216/216 | 216/216 | 92/216 (124 GAP) | 969 (3.271 / 4.486) | 1065 (4.931) | 174 / 159 | 213 | 3.2222 | True |

## Raw Calls by Source and Condition (incl. misses)

| Seed | Condition | Primary std (miss) | Primary tr (miss) | Primary cost | Trusted-only tr (miss) | Trusted-only cost | Standard-only std (miss) | Standard-only GAP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | intact | 59 (12) | 54 (0) | 329 | 72 (9) | 360 | 48 (16) | 36 |
| 3 | flip_first | 65 (12) | 53 (0) | 330 | 72 (9) | 360 | 45 (16) | 42 |
| 3 | flip_second | 64 (12) | 52 (0) | 324 | 72 (9) | 360 | 42 (16) | 43 |
| 4 | intact | 55 (11) | 54 (0) | 325 | 71 (9) | 355 | 40 (10) | 36 |
| 4 | flip_first | 59 (11) | 52 (0) | 319 | 71 (9) | 355 | 36 (10) | 44 |
| 4 | flip_second | 60 (11) | 53 (0) | 325 | 71 (9) | 355 | 37 (10) | 44 |

## Path Predictions for Hypothetical Completions

One set of eight completion predictions per (graph, goal), billed per arm and condition.

| Seed | Executed once | Primary total | Trusted-only total | Standard-only total |
| --- | --- | --- | --- | --- |
| 3 | 2241 | 6723 | 6723 | 6723 |
| 4 | 2218 | 6654 | 6654 | 6654 |

## Gate Checks

| Check | Seed 3 | Seed 4 |
| --- | --- | --- |
| `primary_exact_216` | True | True |
| `trusted_only_exact_216` | True | True |
| `primary_resolves_every_standard_gap` | True | True |
| `primary_lower_cost_than_trusted_only` | True | True |
| `primary_fewer_trusted_calls_than_trusted_only` | True | True |
| `both_sources_used_overall` | True | True |
| `perfect_atomic_reads` | True | True |
| `j63_cut_integrity` | True | True |
| `stable_6_of_6` | True | True |
| `finite_and_zero_ties` | True | True |
| `all_576_hypotheses_match_oracle` | True | True |
| `leakage_passed` | True | True |

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.source_choice --data-root .data --checkpoint-root .checkpoints
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_source_choice.py tests/test_flipped_store.py
```

## Scope and Limitations

- Fixed synthetic two-route simple-cycle topology with explicit two-gap prior.
- Trusted verification assumed; at most one reversed cross link in the standard store; misses reliable.
- Hand-written exhaustive planner over 24 worlds with uniform prior and assumed unit costs (1 vs 5).
- Break-even trusted price is computed for the fixed observed traces only (changing prices would change the optimal policy).
- Reused J08 checkpoints (seeds 3 and 4); no general safety or speedup claim.
