# J253. Goal planning under missing evidence vs exhausted search

**Overall gate:** PASS

Uses unchanged J244/J243 `train_seed` (256 parameters, frozen before test generation) on fresh seeds `[295, 296, 297]`, held-out layout only (512 graphs/seed, 12 goals/graph, exact `h=4`), with one uniformly deleted clause per graph (`default_rng(seed*1000+53)`). Before each step, checks `max_i min(cos(state, key_i), R[i, action]) >= 0.50`; accepts best unblocked endpoint if `cos >= 0.80`, else `UNKNOWN` if any plan blocked, otherwise `UNREACHABLE`.

> **Disclosure:** Conservative evidence policy, not logical impossibility under permutation priors. Uses supplied exhaustive search over 16 binary plans, fixed threshold rules (`0.50`, `0.80`), correlated goals (all 12 nodes per graph share the same deletion), and a limited synthetic grammar (two Hamiltonian cycles).

## Per-Seed Results

| Seed | BlockAcc | SOLVED (n/acc) | UNKNOWN (n/acc) | UNREACH (n/acc) | Alt (n/acc) | HidOnly (n) | Unsupp | HO→Unr | Pass |
|---:|---:|:---:|:---:|:---:|:---:|---:|---:|---:|:---:|
| 295 | 100.00% | 4507/100.00% | 1425/100.00% | 212/100.00% | 3783/100.00% | 423 | 0 | 0 | True |
| 296 | 100.00% | 4447/100.00% | 1507/100.00% | 190/100.00% | 3725/100.00% | 470 | 0 | 0 | True |
| 297 | 100.00% | 4375/100.00% | 1609/100.00% | 160/100.00% | 3755/100.00% | 502 | 0 | 0 | True |

## Overall Accuracy vs Controls

| Seed | Policy | Ignore blocking | Δ vs ignore | Blanket UNKNOWN | Δ vs blanket |
|---:|---:|---:|---:|---:|---:|
| 295 | 100.00% | 74.58% | +25.42pp | 38.43% | +61.57pp |
| 296 | 100.00% | 73.13% | +26.87pp | 39.37% | +60.63pp |
| 297 | 100.00% | 71.99% | +28.01pp | 38.88% | +61.12pp |

## Replication and limits

Both the [original](plan-gaps.json) and [repeat](plan-gaps-repeat.json)
passed on the same 1,536 graphs. Each run solved 13,329 goals, marked
4,541 unknown and rejected 562 as unreachable in exactly four steps.
The solved count includes 11,263 cases with another plan blocked.
All 1,395 goals reachable only through the deleted clause were marked
unknown. Ignoring gaps scored 74.51%, 73.05% and 71.94% in the repeat.
Blanket abstention scores matched the first run shown above.

The learned router supplies transitions. The search and uncertainty policy
are handwritten. Unknown means the visible search found no solution and at
least one plan lacked evidence. It does not imply the missing clause would
solve the problem. The implementation continues all rollouts to support the
comparison that ignores blocking. The main policy excludes blocked endpoints.
