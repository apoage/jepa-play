# J47: Long Paths (Fresh Checkpoints & Exhaustive L=5, 8 Direction Patterns)

## Summary

- Primary gate (each seed & length: >=90% each class, >=20pp over 2-step & transposed, leakage pass): **PASS**
- Strong claim (>=5pp overall over paired unregularized J45 each cell): **PASS**
- Arm: `infonce`, K=`4`, length=`72`, held-out seeds=`[3, 4]`, lengths=`[5, 8]`
- Networks: `j46.train_stable_message_net(seed)` and `j45.train_message_net(seed)` trained sequentially once per seed before test (`563` params each, 6 patterns only).
- Balanced masks: each uniform mask repeated `2**L - 2` times (30 for L=5, 254 for L=8) and each mixed mask once (90 total for L=5, 762 for L=8). Distinct direction patterns are 32 (L=5) and 256 (L=8); repetitions are not independent logical examples.
- Disclosure: fixed graph structure (paths of `L+1` nodes), supplied endpoints `(X, Y)` and horizon `L`, class weighting by repetition, supplied stability inductive bias (`R`), and candidate restriction `[a, b]` on frozen J08 atomic reads. No claim of general reasoning.

## Training & Leakage Checks

| Seed | Params | Stable ok | J45 ok | W2[1] trained | Full-len in train | Unk | Trunc | Unique clauses | Leakage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 563 | 6/6 | 6/6 | False | 0 | 0 | 0 | 760 | True |
| 4 | 563 | 6/6 | 6/6 | True | 0 | 0 | 0 | 760 | True |

## Whole-Path Accuracy

| Seed | L | Total | Distinct masks | Stable (Primary) | J45 (Unreg) | 2-step | Transposed | BFS | Stable (Gold) | P-J45 | Gate | Strong >=5pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 5 | 90 | 32 | 90/90 (1.000) | 40/90 (0.444) | 30/90 (0.333) | 30/90 (0.333) | 90/90 (1.000) | 90/90 (1.000) | +50 (+0.556) | PASS | PASS |
| 3 | 8 | 762 | 256 | 762/762 (1.000) | 329/762 (0.432) | 254/762 (0.333) | 254/762 (0.333) | 762/762 (1.000) | 762/762 (1.000) | +433 (+0.568) | PASS | PASS |
| 4 | 5 | 90 | 32 | 90/90 (1.000) | 5/90 (0.056) | 30/90 (0.333) | 30/90 (0.333) | 90/90 (1.000) | 90/90 (1.000) | +85 (+0.944) | PASS | PASS |
| 4 | 8 | 762 | 256 | 762/762 (1.000) | 353/762 (0.463) | 254/762 (0.333) | 254/762 (0.333) | 762/762 (1.000) | 762/762 (1.000) | +409 (+0.537) | PASS | PASS |

## Per-Class Accuracy (Stable Primary) & Edge Accuracy

| Seed | L | Left | Right | Cannot tell | Edge acc | Edge ties |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | 5 | 30/30 (1.000) | 30/30 (1.000) | 30/30 (1.000) | 450/450 (1.000) | 0 |
| 3 | 8 | 254/254 (1.000) | 254/254 (1.000) | 254/254 (1.000) | 6096/6096 (1.000) | 0 |
| 4 | 5 | 30/30 (1.000) | 30/30 (1.000) | 30/30 (1.000) | 450/450 (1.000) | 0 |
| 4 | 8 | 254/254 (1.000) | 254/254 (1.000) | 254/254 (1.000) | 6096/6096 (1.000) | 0 |

## Costs & Limitations

- Total elapsed seconds: `27.277`
- Identical clause strings are deduplicated before running the frozen J08 InfoNCE core.
- Limitations: fixed path topology, supplied horizon `L` and endpoints `(X, Y)`, class-balanced repetition of uniform masks, supplied stability regularizer `R`, candidate-restricted atomic reads. No claim of general reasoning.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.long_paths --data-root .data --checkpoint-root .checkpoints
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_long_paths.py
```
