# J54: Learned Lookup Value from Short Chain Outcomes

## Summary

- Overall gate (both seeds pass): **PASS**
- Arm: `infonce`, reused J08 seeds=`[3, 4]`, query seed offset=`+1000` (720 paired J53 queries/seed), step cap=`9`
- Value fit: JAX float32 dual ridge (6x6) on `[h, 1]` with penalty=`0.01` (including bias), cost=`0.25`, 6 short F/R prefixes (length 1 and 2). No weights saved.
- Limitations: synthetic oracle outcome supervision, reused seeds (3, 4), fixed junction topology, search/cache/voting still hand-written, offline atomic indexing. No runtime speedup claim.

## Gate & Accuracy

| Seed | Stable | Atomic (ties) | Leakage | Learned | Negated | Hand | Exhaustive | L/E calls | L/H calls | L-N | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 6/6 | 5400/5400 (0) | True | 720/720 | 320/720 | 720/720 | 720/720 | 0.9226 | 1.0000 | 400 | PASS |
| 4 | 6/6 | 5400/5400 (0) | True | 720/720 | 320/720 | 720/720 | 720/720 | 0.9171 | 1.0000 | 400 | PASS |

## Per-Arm Resources & Error Breakdown

| Seed | Arm | Calls | Readouts | Rows | Clean err | Conflict err | Silent dir | Abstain (unk) | Ties |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | learned | 4318 | 6768 | 9276 | 0 | 0 | 0 | 0 | 0 |
| 3 | negated | 720 | 1440 | 1440 | 240 | 160 | 0 | 160 | 0 |
| 3 | hand | 4318 | 6768 | 9276 | 0 | 0 | 0 | 0 | 0 |
| 3 | exhaustive | 4680 | 9360 | 10080 | 0 | 0 | 0 | 0 | 0 |
| 4 | learned | 4292 | 6748 | 9224 | 0 | 0 | 0 | 0 | 0 |
| 4 | negated | 720 | 1440 | 1440 | 240 | 160 | 0 | 160 | 0 |
| 4 | hand | 4292 | 6748 | 9224 | 0 | 0 | 0 | 0 | 0 |
| 4 | exhaustive | 4680 | 9360 | 10080 | 0 | 0 | 0 | 0 | 0 |

## Training Targets & Predictions (No Weights Saved)

| Seed | Prefix | Target | Learned pred | Negated pred |
| --- | --- | --- | --- | --- |
| 3 | `F` | 0.2500 | 0.2489 | -0.2489 |
| 3 | `R` | 0.2500 | 0.2492 | -0.2492 |
| 3 | `FF` | 0.2500 | 0.2499 | -0.2499 |
| 3 | `FR` | -0.2500 | -0.2476 | 0.2476 |
| 3 | `RF` | -0.2500 | -0.2478 | 0.2478 |
| 3 | `RR` | 0.2500 | 0.2499 | -0.2499 |
| 4 | `F` | 0.2500 | 0.2488 | -0.2488 |
| 4 | `R` | 0.2500 | 0.2490 | -0.2490 |
| 4 | `FF` | 0.2500 | 0.2498 | -0.2498 |
| 4 | `FR` | -0.2500 | -0.2471 | 0.2471 |
| 4 | `RF` | -0.2500 | -0.2480 | 0.2480 |
| 4 | `RR` | 0.2500 | 0.2498 | -0.2498 |

## Decisions vs Hand at Encountered Non-Target Prefixes

| Seed | Arm | Both continue | Both stop | Policy only | Hand only |
| --- | --- | --- | --- | --- | --- |
| 3 | learned | 4742 | 1066 | 0 | 0 |
| 3 | negated | 0 | 0 | 0 | 1440 |
| 3 | exhaustive | 4742 | 0 | 3178 | 0 |
| 4 | learned | 4714 | 1074 | 0 | 0 |
| 4 | negated | 0 | 0 | 0 | 1440 |
| 4 | exhaustive | 4714 | 0 | 3206 | 0 |

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.lookup_value --data-root .data --checkpoint-root .checkpoints
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_lookup_value.py
```
