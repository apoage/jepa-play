# J233. Crossing two open paths

J232 trained 50,950 parameters per seed on one update of a 12-cycle with random bindings and fixed verbs. All three fits froze before the first paired prompt. Each seed used 512 pairs and a fresh bank of 24 codes. Local integer IDs recur. Both arms share verb flips and clause order. Only the destinations of the two fourth edges change among 22 clauses. Eight continuous updates precede nearest-code scoring.

Each seed requires split and freeze checks, 95% paired correctness through step 3 and at step 4, 90% paired at step 8, and a 40 percentage point crossed advantage over each control. Each repeat must pass separately.

| Seed | Condition | k1 | k2 | k3 | k4 | k5 | k6 | k7 | k8 |
|---|---|---|---|---|---|---|---|---|---|
| 247 | control | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 247 | crossed | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 248 | control | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 248 | crossed | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 249 | control | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 249 | crossed | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |

| Seed | Prefix | Both 4 | Both 8 | Switch correct | Stale | Single | Split | Frozen | Pass |
|---|---|---|---|---|---|---|---|---|---|
| 247 | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | True | True | True |
| 248 | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | True | True | True |
| 249 | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | True | True | True |

Switch correct counts changed predictions that reach the crossed endpoint over all pairs. Stale scores the original eighth prediction against that endpoint. Single scores the crossed first prediction against it. Both controls aim at different nodes by design. Independent symbolic traversal matches every target in both conditions.

This measures fixed-depth transfer on synthetic text. It does not evaluate a trained direct predictor, autonomous stopping or general language.

## Replication and scope

Each run solved all 1,536 pairs in both conditions at every step. The
[independent retraining](crossed-paths-repeat.json) used the same prompts
and produced distinct fitted fingerprints. The smallest gap between the
top two scores exceeded 0.577. GPU cosine estimates reached 1.000235,
within the 0.001 rounding allowance used in J232.

Training used cycles and a one-step target. Testing used two open paths
with the same two verb templates, a supplied start and an explicit budget
of eight updates. Each pair preserves the token counts. The two changed
destinations alter which path the model should follow after step three.
The experiment tests sensitivity to those changes with a unique next
link. It leaves missing or conflicting links and new wording open.
