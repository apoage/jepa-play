# J205-residual-bound

This retrospective check uses the [J204 queries](reply-check.md) and their exact repeat. The two files represent the same 1,536 queries. Each row below uses 512 queries per condition. Acc, Flag and SW count accepted replies, abstentions and silently accepted wrong plans.

Accept the nearest plan when its predicted squared distance is at most t. Each seed needs 487 honest acceptances and 461 honest successes. Each corruption needs 461 abstentions and zero silently wrong plans. Success uses the original simulator goal with L2 tolerance 0.10.

The smallest cutoff meeting both honest requirements gives the fewest possible silent errors at that coverage. Increasing it can only add accepted plans. A zero-error cutoff must exclude ties at the first wrong distance. This bound applies only to these rows and this decision rule.

## Primary (`sha256:c4369dae9473...`)

Shared-cutoff feasibility: **FAIL**
(J204 original fixed `t=0.01`: **FAIL**)

Shared smallest honest-feasible `t`: `0.00704166711896344`

### Per-seed smallest honest-feasible bound (diagnostic)

| Seed | Min honest `t` | All gates? | Honest (Acc/Flag/SW) | `shift_8` (Acc/Flag/SW) | `shift_64` (Acc/Flag/SW) |
|---:|---:|---|---|---|---|
| 229 | 0.00634447 | NO | 487/25/0 | 59/453/59 | 0/512/0 |
| 230 | 0.00668741 | NO | 487/25/0 | 48/464/48 | 0/512/0 |
| 231 | 0.00704167 | NO | 487/25/0 | 43/469/43 | 0/512/0 |

### Shared bound by seed

| Seed | All gates? | Honest (Acc/Flag/SW) | `shift_8` (Acc/Flag/SW) | `shift_64` (Acc/Flag/SW) |
|---:|---|---|---|---|
| 229 | NO | 501/11/0 | 66/446/66 | 1/511/1 |
| 230 | NO | 495/17/0 | 48/464/48 | 0/512/0 |
| 231 | NO | 487/25/0 | 43/469/43 | 0/512/0 |

### Max honest coverage with zero silent wrong (both corruptions)

| Seed | Empty wrong set? | First wrong residual | Max honest accepted | Max honest accepted ok |
|---:|---|---:|---:|---:|
| 229 | NO | 0.00222386 | 103/512 | 103/512 |
| 230 | NO | 0.00171056 | 45/512 | 45/512 |
| 231 | NO | 0.00207992 | 105/512 | 105/512 |

## Repeat (`sha256:c4369dae9473...`)

Shared-cutoff feasibility: **FAIL**
(J204 original fixed `t=0.01`: **FAIL**)

Shared smallest honest-feasible `t`: `0.00704166711896344`

### Per-seed smallest honest-feasible bound (diagnostic)

| Seed | Min honest `t` | All gates? | Honest (Acc/Flag/SW) | `shift_8` (Acc/Flag/SW) | `shift_64` (Acc/Flag/SW) |
|---:|---:|---|---|---|---|
| 229 | 0.00634447 | NO | 487/25/0 | 59/453/59 | 0/512/0 |
| 230 | 0.00668741 | NO | 487/25/0 | 48/464/48 | 0/512/0 |
| 231 | 0.00704167 | NO | 487/25/0 | 43/469/43 | 0/512/0 |

### Shared bound by seed

| Seed | All gates? | Honest (Acc/Flag/SW) | `shift_8` (Acc/Flag/SW) | `shift_64` (Acc/Flag/SW) |
|---:|---|---|---|---|
| 229 | NO | 501/11/0 | 66/446/66 | 1/511/1 |
| 230 | NO | 495/17/0 | 48/464/48 | 0/512/0 |
| 231 | NO | 487/25/0 | 43/469/43 | 0/512/0 |

### Max honest coverage with zero silent wrong (both corruptions)

| Seed | Empty wrong set? | First wrong residual | Max honest accepted | Max honest accepted ok |
|---:|---|---:|---:|---:|
| 229 | NO | 0.00222386 | 103/512 | 103/512 |
| 230 | NO | 0.00171056 | 45/512 | 45/512 |
| 231 | NO | 0.00207992 | 105/512 | 105/512 |
