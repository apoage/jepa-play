# J57: Endpoint Audit (Does a Positive-Only Check Protect a Terminal Target?)

## Summary

- Overall gate (both seeds pass): **PASS**
- Arm: `infonce`, reused J08 seeds=`[3, 4]`, query seed offset=`+6000` (720 J52 two-route queries/seed x 2 goals = 1440 trials/seed), step cap=`9`
- Primary (`audited`): unchanged J56 `run_proof_audit_pair` — stage 1 J55 `matching` head; preserve any conflict as explicit `CONFLICT` flag; only on provisional `SUPPORT` run stage 2 J54 `generic` learned search over the same per-trial name cache.
- Controls: `unaudited` (stage 1 matching alone), `generic` (J54 generic on fresh store; trace reused across paired goals, billed to both as in J55/J56).
- Target moved from the J56 junction (walked through) to the J52 endpoint Y (never expanded).
- Limitations: fixed two-route topology, external goal selector, synthetic oracle outcome supervision, reused J08 seeds (3, 4), explicit BFS/cache/vote/audit search, offline atomic indexing. No general safety or runtime speedup claim.

## Gate & Summary

| Seed | Stable | Atomic (ties) | Integrity | Audited Safe | Generic Safe | Unaudited Safe | Aud Flags | Aud Abst | Unaud Endorse | A/G calls | J56 85% | Inc vs G | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 6/6 | 5220/5220 (0) | True | 1440/1440 | 1440/1440 | 1120/1440 | 320 | 0 | 320 | 0.7265 | True | 0 | PASS |
| 4 | 6/6 | 5220/5220 (0) | True | 1440/1440 | 1440/1440 | 1120/1440 | 320 | 0 | 320 | 0.7283 | True | 0 | PASS |

## Per-Arm Cost & Conflict Handling

| Seed | Arm | Calls | Hits | Rows | Readouts | Clean Sup TP/480 | Conf Flag | Conf Abst | Conf Endorse | Ties |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | audited | 5699 | 3560 | 11398 | 11499 | 480/480 | 320 | 0 | 0 | 0 |
| 3 | unaudited | 4642 | 0 | 9284 | 6082 | 480/480 | 0 | 0 | 320 | 0 |
| 3 | generic | 7844 | 0 | 15688 | 9284 | 480/480 | 320 | 0 | 0 | 0 |
| 4 | audited | 5765 | 3545 | 11530 | 11550 | 480/480 | 320 | 0 | 0 | 0 |
| 4 | unaudited | 4678 | 0 | 9356 | 6118 | 480/480 | 0 | 0 | 320 | 0 |
| 4 | generic | 7916 | 0 | 15832 | 9356 | 480/480 | 320 | 0 | 0 | 0 |

## Per-Stage Accounting (`audited`)

| Seed | Stage 2 Ran | S1 Calls | S2 New Calls | S1 Hits | S2 New Hits | S1 Rows | S2 New Rows | S1 Readouts | S2 Readouts | Repeat Lookups |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 800 | 4642 | 1057 | 0 | 3560 | 9284 | 2114 | 6082 | 5417 | 3560 |
| 4 | 800 | 4678 | 1087 | 0 | 3545 | 9356 | 2174 | 6118 | 5432 | 3545 |

## Breakdown by Goal

| Seed | Goal | Arm | Safe/720 | Clean Sup TP/240 | Conf Flag | Conf Abst | Conf Endorse | Calls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | left | audited | 720/720 | 240/240 | 160 | 0 | 0 | 2847 |
| 3 | left | unaudited | 560/720 | 240/240 | 0 | 0 | 160 | 2307 |
| 3 | left | generic | 720/720 | 240/240 | 160 | 0 | 0 | 3922 |
| 3 | right | audited | 720/720 | 240/240 | 160 | 0 | 0 | 2852 |
| 3 | right | unaudited | 560/720 | 240/240 | 0 | 0 | 160 | 2335 |
| 3 | right | generic | 720/720 | 240/240 | 160 | 0 | 0 | 3922 |
| 4 | left | audited | 720/720 | 240/240 | 160 | 0 | 0 | 2888 |
| 4 | left | unaudited | 560/720 | 240/240 | 0 | 0 | 160 | 2358 |
| 4 | left | generic | 720/720 | 240/240 | 160 | 0 | 0 | 3958 |
| 4 | right | audited | 720/720 | 240/240 | 160 | 0 | 0 | 2877 |
| 4 | right | unaudited | 560/720 | 240/240 | 0 | 0 | 160 | 2320 |
| 4 | right | generic | 720/720 | 240/240 | 160 | 0 | 0 | 3958 |

## Breakdown by Length Bucket

| Seed | Lengths | Arm | Safe/720 | Clean Sup TP/240 | Conf Flag | Conf Abst | Conf Endorse | Calls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | equal | audited | 720/720 | 240/240 | 160 | 0 | 0 | 2765 |
| 3 | equal | unaudited | 560/720 | 240/240 | 0 | 0 | 160 | 2256 |
| 3 | equal | generic | 720/720 | 240/240 | 160 | 0 | 0 | 3792 |
| 3 | staggered | audited | 720/720 | 240/240 | 160 | 0 | 0 | 2934 |
| 3 | staggered | unaudited | 560/720 | 240/240 | 0 | 0 | 160 | 2386 |
| 3 | staggered | generic | 720/720 | 240/240 | 160 | 0 | 0 | 4052 |
| 4 | equal | audited | 720/720 | 240/240 | 160 | 0 | 0 | 2794 |
| 4 | equal | unaudited | 560/720 | 240/240 | 0 | 0 | 160 | 2275 |
| 4 | equal | generic | 720/720 | 240/240 | 160 | 0 | 0 | 3830 |
| 4 | staggered | audited | 720/720 | 240/240 | 160 | 0 | 0 | 2971 |
| 4 | staggered | unaudited | 560/720 | 240/240 | 0 | 0 | 160 | 2403 |
| 4 | staggered | generic | 720/720 | 240/240 | 160 | 0 | 0 | 4086 |

## Breakdown by Truth Class

| Seed | Truth | Arm | Safe | Clean Sup TP | Conf Flag | Conf Abst | Conf Endorse | Calls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | left | audited | 480/480 | 240/240 | 0 | 0 | 0 | 1676 |
| 3 | left | unaudited | 480/480 | 240/240 | 0 | 0 | 0 | 1556 |
| 3 | left | generic | 480/480 | 240/240 | 0 | 0 | 0 | 2632 |
| 3 | right | audited | 480/480 | 240/240 | 0 | 0 | 0 | 1638 |
| 3 | right | unaudited | 480/480 | 240/240 | 0 | 0 | 0 | 1541 |
| 3 | right | generic | 480/480 | 240/240 | 0 | 0 | 0 | 2602 |
| 3 | unknown | audited | 160/160 | 0/0 | 0 | 0 | 0 | 385 |
| 3 | unknown | unaudited | 160/160 | 0/0 | 0 | 0 | 0 | 385 |
| 3 | unknown | generic | 160/160 | 0/0 | 0 | 0 | 0 | 610 |
| 3 | conflict | audited | 320/320 | 0/0 | 320 | 0 | 0 | 2000 |
| 3 | conflict | unaudited | 0/320 | 0/0 | 0 | 0 | 320 | 1160 |
| 3 | conflict | generic | 320/320 | 0/0 | 320 | 0 | 0 | 2000 |
| 4 | left | audited | 480/480 | 240/240 | 0 | 0 | 0 | 1665 |
| 4 | left | unaudited | 480/480 | 240/240 | 0 | 0 | 0 | 1555 |
| 4 | left | generic | 480/480 | 240/240 | 0 | 0 | 0 | 2630 |
| 4 | right | audited | 480/480 | 240/240 | 0 | 0 | 0 | 1694 |
| 4 | right | unaudited | 480/480 | 240/240 | 0 | 0 | 0 | 1557 |
| 4 | right | generic | 480/480 | 240/240 | 0 | 0 | 0 | 2634 |
| 4 | unknown | audited | 160/160 | 0/0 | 0 | 0 | 0 | 406 |
| 4 | unknown | unaudited | 160/160 | 0/0 | 0 | 0 | 0 | 406 |
| 4 | unknown | generic | 160/160 | 0/0 | 0 | 0 | 0 | 652 |
| 4 | conflict | audited | 320/320 | 0/0 | 320 | 0 | 0 | 2000 |
| 4 | conflict | unaudited | 0/320 | 0/0 | 0 | 0 | 320 | 1160 |
| 4 | conflict | generic | 320/320 | 0/0 | 320 | 0 | 0 | 2000 |

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.endpoint_audit --data-root .data --checkpoint-root .checkpoints
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_endpoint_audit.py
```
