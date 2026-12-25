# J58: Resume Audit (Resume Skipped Branches Without Replaying Proof Steps)

## Summary

- Overall gate (both seeds pass): **PASS**
- Arm: `infonce`, reused J08 seeds=`[3, 4]`, query seed offset=`+7000` (720 J52 two-route queries/seed x 2 goals = 1440 trials/seed), step cap=`9`
- Primary (`resumed`): stage 1 J55 `matching` BFS preserving rejected non-target continuations in a deferred queue `(node, depth, h, visited)`, per-name votes, and name cache; on provisional `SUPPORT`, evaluates J54 `generic` value on deferred states and continues BFS from positive ones without replaying paths.
- Controls: `restarted` (unchanged J56 `run_proof_audit_pair`), `generic` (J54 generic on fresh store; trace reused across paired goals, billed to both as in J55/J56/J57).
- Disclosed assumption: matching continuations are a subset of generic continuations; checked offline via requested name sets and stage answers on audited trials.
- Limitations: fixed two-route topology, external goal selector, synthetic oracle outcome supervision, reused J08 seeds (3, 4), explicit BFS/cache/vote/resume search, offline atomic indexing. No general safety or runtime speedup claim.

## Gate & Summary

| Seed | Stable | Atomic (ties) | Integrity | Resumed Safe | Restarted Safe | Generic Safe | R/G Calls | R/G Readouts | R/Rst Readouts | Inc vs G | Inc vs Rst | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 6/6 | 5220/5220 (0) | True | 1440/1440 | 1440/1440 | 1440/1440 | 0.7298 | 0.7716 | 0.6231 | 0 | 0 | PASS |
| 4 | 6/6 | 5220/5220 (0) | True | 1440/1440 | 1440/1440 | 1440/1440 | 0.7279 | 0.7698 | 0.6232 | 0 | 0 | PASS |

## Per-Arm Cost & Conflict Handling

| Seed | Arm | Calls | Hits | Rows | Readouts | Clean Sup TP/480 | Conf Flag | Conf Endorse | Ties |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | resumed | 5739 | 0 | 11478 | 7179 | 480/480 | 320 | 0 | 0 |
| 3 | restarted | 5739 | 3543 | 11478 | 11522 | 480/480 | 320 | 0 | 0 |
| 3 | generic | 7864 | 0 | 15728 | 9304 | 480/480 | 320 | 0 | 0 |
| 4 | resumed | 5759 | 0 | 11518 | 7199 | 480/480 | 320 | 0 | 0 |
| 4 | restarted | 5759 | 3552 | 11518 | 11551 | 480/480 | 320 | 0 | 0 |
| 4 | generic | 7912 | 0 | 15824 | 9352 | 480/480 | 320 | 0 | 0 |

## Deferred Queue & Value Evaluations by Trigger (`resumed`)

| Seed | Trigger | Trials | Res Calls | Rst Calls | Gen Calls | Res Readouts | Rst Readouts | Gen Readouts | S1 Val Evals | S2 Def Val Evals | S2 Exp Val Evals | Peak Def States | Peak Def Vec Bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | s2_ran | 800 | 4630 | 4630 | 4630 | 5430 | 9773 | 5430 | 3356 | 613 | 727 | 1 | 64 |
| 3 | s2_skipped | 640 | 1109 | 1109 | 3234 | 1749 | 1749 | 3874 | 1681 | 0 | 0 | 2 | 128 |
| 4 | s2_ran | 800 | 4635 | 4635 | 4635 | 5435 | 9787 | 5435 | 3351 | 599 | 730 | 1 | 64 |
| 4 | s2_skipped | 640 | 1124 | 1124 | 3277 | 1764 | 1764 | 3917 | 1695 | 0 | 0 | 2 | 128 |

## Offline Subset Assumption Check (Audited Trials)

| Seed | Audited Trials | Names Subset of Generic | Names Equal Generic | Final Answer Matches Generic |
| --- | --- | --- | --- | --- |
| 3 | 800 | 800 | 800 | 800 |
| 4 | 800 | 800 | 800 | 800 |

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.resume_audit --data-root .data --checkpoint-root .checkpoints
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_resume_audit.py
```
