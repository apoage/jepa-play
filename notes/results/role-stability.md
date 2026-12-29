# Round 171 · Exact transport with a discrete sender

The [one-step predictor](role-operator.md) lost precision as it mixed objects. Reusing the same scores and choosing the highest-probability sender at each receiver preserved every bit of every final encoded object after 256 commands. **The supervised predictor also passed.** The extra stability comes from how we apply the routing decision. A scripted exchange is exact too.

| Frozen operator | Correct commands / 1,590 | Exact final worlds / 1,152, discrete | Exact final worlds, soft | Smallest probability gap |
|---|---:|---:|---:|---:|
| JEPA | 1,590 | 1,152 | 0 | 0.8835 |
| Supervised | 1,590 | 1,152 | 0 | 0.1342 |
| Authored | 1,590 | 1,152 | 3 | 1.0000 |
| Authored then JEPA | 1,590 | 1,152 | 3 | 1.0000 |
| Shuffled commands | 9 | 72 | 0 | 0.3817 |
| Random | 3 | 0 | 0 | 0 |

For each of three fits, we checked every pair plus no-op at 3, 8 and 32 slots. The 4,337 active values and FP32 encoding stayed fixed. The harness supplies slots and command flags. A hand-written argmax and gather applies the learned message scores. No assignment repair, normalization, or new object observations occur. The operator does not choose the command here.

Each condition required finite, collision-free routing, entirely correct sender choices, top-two probability gap above 0.0001, and all final states bit-exact with a lower median relative L2 error than soft transport. Soft JEPA medians ranged from 0.770 to 0.985. A positive gap alone is insufficient, as the shuffled control shows. Independent review composed the saved routing maps and checked the final words against the initial FP32 payloads and ground truth.

Run the Python module `experiments.role_stability FITS OUT` using [round 170 fits](role-operator.md). Use a separate output with `--dev` first. Development seed 11, held seed 877500, 128 shared worlds per size, 256 commands uniform over pairs and no-op, fits 11–13, JAX FP32 highest. The 1,152 outcomes count the same 384 worlds three times. No teacher, external memory or additional training.
