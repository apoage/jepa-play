# J63: Sequential Query Planning Under Two Interior Gaps

## Summary

- Overall gate: **PASS**
- Seeds: `[3, 4]`, query seed offset: `+12000` (36 stratified graphs, `cut_both` only, 2 goals = 72 trials/seed, 576 hypotheticals/seed)
- Explicit prior: one simple cycle missing two nonadjacent interior edges leaving two components.
- Store assumption: COMPLETE trusted exact-pair store (`None` means edge is absent).
- Truth scored against COMPLETE original directed reachability only after policy runs.

| Seed | Adaptive exact (S/C/U) | Adaptive calls (hit/miss) | Pred uniform mean | Lexical calls (hit/miss) | Full-recon calls | Ratio vs FR | Off GAP / non-GAP (err) | Passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 72/72 (24/16/32) | 77 (66/11, max 2) | 0.924 (act 1.069) | 103 (78/25, max 3) | 184 (max 3) | 0.418 | 46 / 26 (0) | True |
| 4 | 72/72 (24/16/32) | 74 (63/11, max 3) | 0.910 (act 1.028) | 86 (69/17, max 3) | 170 (max 3) | 0.435 | 44 / 28 (0) | True |

## Goal Splits

| Seed | Goal | Trials | Ad exact | Ad calls | Lx calls | FR calls | Off GAP | Off non-GAP | Ad pred mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | left | 36 | 36 | 37 | 50 | 92 | 23 | 13 | 0.917 |
| 3 | right | 36 | 36 | 40 | 53 | 92 | 23 | 13 | 0.931 |
| 4 | left | 36 | 36 | 37 | 42 | 85 | 22 | 14 | 0.931 |
| 4 | right | 36 | 36 | 37 | 44 | 85 | 22 | 14 | 0.889 |

## Gate Checks

| Check | Seed 3 | Seed 4 |
| --- | --- | --- |
| `adaptive_exact_72_of_72` | True | True |
| `lexical_exact_72_of_72` | True | True |
| `all_576_hypotheses_match_oracle` | True | True |
| `zero_offline_non_gap_mistakes` | True | True |
| `adaptive_strictly_below_lexical` | True | True |
| `adaptive_le_85pct_full_recon` | True | True |
| `max_3_calls_per_trial` | True | True |
| `perfect_atomic_reads` | True | True |
| `j61_integrity_adapted` | True | True |
| `stable_6_of_6` | True | True |
| `finite_and_zero_ties` | True | True |
| `leakage_passed` | True | True |

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.two_gaps --data-root .data --checkpoint-root .checkpoints
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_two_gaps.py tests/test_gap_query.py
```

## Limitations

- Fixed synthetic two-route simple-cycle topology with explicit two-gap cycle prior.
- COMPLETE trusted exact-pair store assumption (`None` interpreted as absent edge).
- Hand-written exhaustive decision-tree planner (no learning or tuning), reused J08 checkpoints (seeds 3 and 4).
- No learned query policy claim, no speedup claim, scored policy experiment only.
