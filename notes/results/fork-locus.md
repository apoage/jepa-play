# The first wrong action is at goal reveal

**Mixed diagnosis.** All 633 failed late episodes at delay one first departed the expert path at the fork. In 627 the controller took the wrong side, in six it abstained. Unseen choices were substantially worse than familiar ones. Four of six detached fits also missed 90% on the training choices. This leaves both fitting and generalization problems.

[Live trace analysis](../../experiments/fork_locus.py) · [Forced prefix](../../experiments/held_fork.py) · [Training and live results](reveal-fit.md)

J563–564 is a post hoc test on the same checkpoints and episodes. For the primary detached diagnosis, require every fit to have ≥80% of late failures first deviate at decision four, ≥90% correct late training choices, a drop of ≥20 percentage points on unseen identities, ≥95% early test accuracy and ≤50% of unseen pairs solved for both goals. A fixed-goal control must solve no pairs. Joint fits are descriptive.

Python supplies four INSPECT_0 steps, then the goal appears at the fork. Use the aligned FP32 policy with highest precision and all seven logits. Score the next action against INSPECT_0 if order equals goal and INSPECT_1 otherwise. For each of 64 training seeds from 555000 and 32 test seeds from 556000, use both orders and both goals. No future observations enter the scan. A pair holds order and identity fixed while changing goal. Replacing both late goals by the first made logits identical within each pair, solving zero pairs. The lead checked every test late fork prediction against its live action. A scripted buffer that stores both previews and compares the goal directly would solve this task.

| Device · seed | Arm | Late train /256 | Late test /128 | Both goals /64 test | Early test /128 |
|---|---|---:|---:|---:|---:|
| RTX 2901 | Detached | 219 | 69 | 7 | 128 |
| RTX 2902 | Detached | 228 | 76 | 18 | 128 |
| RTX 2903 | Detached | 246 | 69 | 15 | 128 |
| CMP 2901 | Detached | 193 | 66 | 7 | 128 |
| CMP 2902 | Detached | 226 | 76 | 17 | 128 |
| CMP 2903 | Detached | 246 | 73 | 17 | 128 |
| RTX 2901 | Joint | 202 | 79 | 17 | 115 |
| RTX 2902 | Joint | 231 | 76 | 16 | 121 |
| RTX 2903 | Joint | 196 | 86 | 22 | 112 |
| CMP 2901 | Joint | 199 | 72 | 11 | 123 |
| CMP 2902 | Joint | 232 | 83 | 22 | 124 |
| CMP 2903 | Joint | 208 | 78 | 18 | 120 |

Run `python -m experiments.fork_locus --eval EVAL` on each saved trace directory and `python -m experiments.held_fork --fit FIT --out OUT` on each matching leased GPU. The next architectural decision is whether a reusable state comparison can support a new goal without losing earlier behavior. There is no parameter-capacity conclusion here.
