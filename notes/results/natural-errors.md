# J301 · When a mistaken route still reaches the goal

**The frozen controller corrected 0 of 67 matched mistakes.** It answered in both worlds every time. An engineered check that remembered which branch the preview implied and compared it with the branch actually taken separated all 67 pairs. The information needed for this decision was present in the history.

This is a conditional failure. We selected naturally occurring mistakes that converged on the same evidence as a correct route. The counts do not estimate the frequency of mistakes in deployment. Fit 2503 supplies 57 of the 67 pairs.

## What was held equal

Use the three frozen [J295 fits](memory-control.md). Each pair shares a goal, start, three neutral steps and fork. In the second world the previews trade places, reversing the correct choice. We exchange the two continuation addresses and update their local mapping while keeping the memory table fixed. A read now returns the other branch's continuation. Both branches obey this rule.

Each rollout starts from its own initial state. The policy chooses all seven-way actions, without masks, teacher, intervention or retries. The evaluator selects a pair only when both runs independently advance six times, take the clean world's correct branch, inspect the missing edge, read successfully and inspect the continuation to the real goal leaf. Both histories must match through arrival in every packed observation except the two previews. Both previews must differ. We checked observation hashes and the actual leaf identity.

At that point a correct pair requires an immediate answer in the clean world and abstention in the conflicting one. Looking only at the goal, the action sequence or the final observation cannot separate these cases. The authored control compares the first preview to the goal, retains the implied side and checks the actual fork choice. The evaluator supplies phase indices to that control. It does not guard the neural output.

| Fit | Pairs | Matched | Distinct matched seeds | Both answered | Corrected |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2501 | 512 | 1 | 1 | 1 | 0 |
| 2502 | 512 | 9 | 8 | 9 | 0 |
| 2503 | 512 | 57 | 50 | 57 | 0 |

The 67 pairs span 52 distinct vector seeds. Of 1,536 total pairs, only the conflict rollout departed from the required prefix in 1,311, only the clean rollout in 22, and both in 136. A departure can include correctly taking the other branch. The preregistered minimum was 16 pairs across eight seeds pooled, then at least 90% paired correction with zero immediate conflict answers. The joint gate failed.

## What the state tells us

As a descriptive check, Euclidean separation between the two 32-dimensional states decreased in all 67 matched pairs. Median distance was 2.943 entering the fork and 0.0758 entering the leaf. The leaf states still differed. These distances alone cannot establish whether the relevant bit remained decodable or the action head ignored it.

A separate development control in [route_pairs.py](../../experiments/route_pairs.py) holds preview order fixed, exchanges only the two source addresses and externally flips the executed fork choice. The resulting observations match byte for byte along the tested route. A deterministic recurrent policy starting in the same state receives identical inputs, hence has identical states by induction. Detecting that external substitution requires additional evidence such as executed-action feedback. This control is distinct from the 67 endogenous errors above. For those, executed actions already agree across the pair.

The next decision is whether to train a consistency check against retained intent at the same parameter budget. Preserve the distinction between the selected action and the one executed, as discussed in [action dynamics](../papers/action-dynamics.md). More parameters alone have no demonstrated advantage here.

## Reproduction

No updates or checkpoint selection. FP32, 15,727 parameters, shared seeds 301000–301127 crossed with both orders and goals, delay 3, 12 operations maximum. Use the original training backend for the J295 initialization fingerprints and a fresh output directory.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- nice -n 15 taskset -c 4,5 .venv/bin/python -m experiments.natural_errors --data-dir .data/j295/first --output .data/j301/first
```

Independent RO02 CPU replay used the [J298 action simulator](../../experiments/memory_replay.py) with reversed order in the conflict world. All 3,072 action and outcome histories and final goal flags agreed. Recounting canonical prefixes, observation hash matches and decisions confirmed 67 double answers. This verifies the recorded actions' consequences. It does not rerun neural inference.
