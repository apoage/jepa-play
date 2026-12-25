# J56: Proof Audit (Check Positive Answers for Hidden Contradictions)

## Summary

- Overall gate (both seeds pass): **FAIL**
- Arm: `infonce`, reused J08 seeds=`[3, 4]`, query seed offset=`+3000` (720 J53 queries/seed x 2 goals = 1440 trials/seed), step cap=`9`
- Primary (`audited`): stage 1 J55 `matching` head; preserve any conflict as explicit `CONFLICT` flag; only on provisional `SUPPORT` run stage 2 J54 `generic` learned search over the same per-trial name cache.
- Controls: `unaudited` (stage 1 matching alone), `generic` (J54 generic on fresh store; trace reused across paired goals, billed to both as in J55).
- Limitations: fixed junction topology, external goal selector, synthetic oracle outcome supervision, reused J08 seeds (3, 4), explicit BFS/cache/vote/audit search, offline atomic indexing. No general safety or speedup claim.

## Why the audit added no protection here

The first pass already flagged every conflict. The search records votes before pruning. On a directed cycle it can follow one direction through the junction and reach the neighbor initially seen in the opposite direction. That name now has two conflicting votes. The audit ran only on clean supports and added 217 store calls and 4,294 readouts across the two seeds. The required 160 mistaken endorsements per seed never occurred.

## Gate & Summary

| Seed | Stable | Atomic (ties) | Integrity | Audited Safe | Generic Safe | Unaudited Safe | Aud Flags | Aud Abst | Unaud Endorse | A/G calls | Inc vs G | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 6/6 | 5400/5400 (0) | True | 1440/1440 | 1440/1440 | 1440/1440 | 320 | 0 | 0 | 0.6986 | 0 | FAIL |
| 4 | 6/6 | 5400/5400 (0) | True | 1440/1440 | 1440/1440 | 1440/1440 | 320 | 0 | 0 | 0.6990 | 0 | FAIL |

## Per-Arm Cost & Conflict Handling

| Seed | Arm | Calls | Hits | Rows | Readouts | Clean Sup TP/240 | Conf Flag | Conf Abst | Conf Endorse | Ties |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | audited | 6008 | 1374 | 12816 | 10334 | 240/240 | 320 | 0 | 0 | 0 |
| 3 | unaudited | 5900 | 0 | 12600 | 8188 | 240/240 | 320 | 0 | 0 | 0 |
| 3 | generic | 8600 | 0 | 18480 | 13496 | 240/240 | 320 | 0 | 0 | 0 |
| 4 | audited | 6003 | 1371 | 12806 | 10338 | 240/240 | 320 | 0 | 0 | 0 |
| 4 | unaudited | 5894 | 0 | 12588 | 8190 | 240/240 | 320 | 0 | 0 | 0 |
| 4 | generic | 8588 | 0 | 18456 | 13500 | 240/240 | 320 | 0 | 0 | 0 |

## Per-Stage Accounting (`audited`)

| Seed | Stage 2 Ran | S1 Calls | S2 New Calls | S1 Hits | S2 New Hits | S1 Rows | S2 New Rows | S1 Readouts | S2 Readouts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 240 | 5900 | 108 | 0 | 1374 | 12600 | 216 | 8188 | 2146 |
| 4 | 240 | 5894 | 109 | 0 | 1371 | 12588 | 218 | 8190 | 2148 |

## Breakdown by Goal

| Seed | Goal | Arm | Safe/720 | Clean Sup TP/120 | Conf Flag | Conf Abst | Conf Endorse | Calls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | left | audited | 720/720 | 120/120 | 160 | 0 | 0 | 2994 |
| 3 | left | unaudited | 720/720 | 120/120 | 160 | 0 | 0 | 2940 |
| 3 | left | generic | 720/720 | 120/120 | 160 | 0 | 0 | 4300 |
| 3 | right | audited | 720/720 | 120/120 | 160 | 0 | 0 | 3014 |
| 3 | right | unaudited | 720/720 | 120/120 | 160 | 0 | 0 | 2960 |
| 3 | right | generic | 720/720 | 120/120 | 160 | 0 | 0 | 4300 |
| 4 | left | audited | 720/720 | 120/120 | 160 | 0 | 0 | 2994 |
| 4 | left | unaudited | 720/720 | 120/120 | 160 | 0 | 0 | 2934 |
| 4 | left | generic | 720/720 | 120/120 | 160 | 0 | 0 | 4294 |
| 4 | right | audited | 720/720 | 120/120 | 160 | 0 | 0 | 3009 |
| 4 | right | unaudited | 720/720 | 120/120 | 160 | 0 | 0 | 2960 |
| 4 | right | generic | 720/720 | 120/120 | 160 | 0 | 0 | 4294 |

## Breakdown by Truth Class

| Seed | Truth | Arm | Safe | Clean Sup TP | Conf Flag | Conf Abst | Conf Endorse | Calls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | left | audited | 240/240 | 120/120 | 0 | 0 | 0 | 908 |
| 3 | left | unaudited | 240/240 | 120/120 | 0 | 0 | 0 | 854 |
| 3 | left | generic | 240/240 | 120/120 | 0 | 0 | 0 | 1468 |
| 3 | right | audited | 240/240 | 120/120 | 0 | 0 | 0 | 922 |
| 3 | right | unaudited | 240/240 | 120/120 | 0 | 0 | 0 | 868 |
| 3 | right | generic | 240/240 | 120/120 | 0 | 0 | 0 | 1496 |
| 3 | unknown | audited | 640/640 | 0/0 | 0 | 0 | 0 | 2098 |
| 3 | unknown | unaudited | 640/640 | 0/0 | 0 | 0 | 0 | 2098 |
| 3 | unknown | generic | 640/640 | 0/0 | 0 | 0 | 0 | 3556 |
| 3 | conflict | audited | 320/320 | 0/0 | 320 | 0 | 0 | 2080 |
| 3 | conflict | unaudited | 320/320 | 0/0 | 320 | 0 | 0 | 2080 |
| 3 | conflict | generic | 320/320 | 0/0 | 320 | 0 | 0 | 2080 |
| 4 | left | audited | 240/240 | 120/120 | 0 | 0 | 0 | 924 |
| 4 | left | unaudited | 240/240 | 120/120 | 0 | 0 | 0 | 864 |
| 4 | left | generic | 240/240 | 120/120 | 0 | 0 | 0 | 1488 |
| 4 | right | audited | 240/240 | 120/120 | 0 | 0 | 0 | 905 |
| 4 | right | unaudited | 240/240 | 120/120 | 0 | 0 | 0 | 856 |
| 4 | right | generic | 240/240 | 120/120 | 0 | 0 | 0 | 1472 |
| 4 | unknown | audited | 640/640 | 0/0 | 0 | 0 | 0 | 2094 |
| 4 | unknown | unaudited | 640/640 | 0/0 | 0 | 0 | 0 | 2094 |
| 4 | unknown | generic | 640/640 | 0/0 | 0 | 0 | 0 | 3548 |
| 4 | conflict | audited | 320/320 | 0/0 | 320 | 0 | 0 | 2080 |
| 4 | conflict | unaudited | 320/320 | 0/0 | 320 | 0 | 0 | 2080 |
| 4 | conflict | generic | 320/320 | 0/0 | 320 | 0 | 0 | 2080 |

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.proof_audit --data-root .data --checkpoint-root .checkpoints
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_proof_audit.py
```
