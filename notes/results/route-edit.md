# J304–305 · Can an action edit use the route the state encodes?

**Keep the original controller.** The edit recovered three longer-delay groups, one per fit, and lost none. That lifts the score from 54/96 to 57/96, short of the required ten percentage point gain. The edited controllers still gave 21 unsupported answers.

| Fit | Delay 1 | Delay 2 | Delay 3 original | Linear | Constant | Reverse | Unsupported original → linear |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2501 | 32 | 31 | 26 | 27 | 26 | 26 | 0 → 0 |
| 2502 | 31 | 31 | 25 | 26 | 25 | 25 | 2 → 2 |
| 2503 | 32 | 32 | 3 | 4 | 3 | 2 | 21 → 19 |

Each delay counts whole groups out of 32. The first two columns are identical across all arms. Every fit and arm passed 31/32 earlier eight-case stopping groups. All unsupported answers in the original and linear arms occurred at delay 3. Fits share worlds, so pooled results describe repeated measurements.

The gate required each edited fit to pass at least 29 groups at every delay and on the earlier task, retain the original group counts or improve at delays 1 and 2 and on the earlier task, and make zero unsupported memory answers. Pooled delay 3 gains had to reach 10 percentage points over original and 5 over each control. Actual gains were 3.125, 3.125 and 4.167 points over original, constant and reverse respectively. All fits failed the delay 3 minimum.

## What changed in the trajectory

Across 8,064 memory episodes per arm, the linear and original policies chose different action sequences in 43 cases, all at delay 3. First differences occurred on step 6 in 31 cases and on step 5 in 12, counting from zero. The edited policy turned 34 failures into successes and no successes into failures. The remaining nine changes left correctness unchanged. The edited policy made 4,625 READ attempts and scanned 36,952 rows. These totals include disconnected attempts with zero scans.

[J302](intent-probe.md) showed that a supervised decoder could recover the intended side **entering** the fork on a selected subset. The action head sees the state **after processing** the fork. This round calibrates that existing head on fresh examples. It does not insert J302's decoder or make its prediction available at inference. The small gain does not establish whether information was lost during the state update or whether a different training objective would make it usable.

## Calibration and controls

Each [J295](memory-control.md) fit retains 15,727 FP32 parameters. We change only the two inspection rows and biases. The separate READ head and all recurrent weights are unchanged. During calibration we force the prefix up to the fork, derive the intended side from the first observed preview versus the goal, and use the post-update state there. Seeds 304000–304063 cross both orders, both goals, delays 1–3 and complete routes with memory disconnected or available. This gives 1,536 calibration examples per fit. Delay 3 is therefore familiar to the edit. The original controller only trained on delays 1 and 2 for this memory task.

For state augmented with a constant one, the linear edit predicts a correction to the side-1 minus side-0 logit difference D. Its target is y × max(0, 1 − yD), where y is +1 for side 1 and −1 for side 0. We minimize mean squared correction error plus the mean squared change over all valid steps in the original 5,760 demonstration episodes and 0.001 times the squared coefficient norm including the intercept. Half the correction goes to side 1 and the opposite half to side 0. The constant arm fits only an intercept. Reverse negates the linear edit. No parameter selection followed scoring.

All fits were calibrated before testing. The evaluator calls the same unmasked seven-action controller at every step with no decision override. The [memory environment](memory-control.md) supplies graph execution, landmarks, exact lookup and the bookmark. A group requires all 28 combinations of two preview orders, two goals and seven memory modes. Test seeds 305000–305031 are shared at every delay, with delay + 9 operations allowed. The earlier stopping test uses seed 305100. Independent RO02 CPU replay verified all 32,256 memory traces, including unique coverage, action outcomes, requests, scans and success. Replay does not recompute the neural logits.

## Reproduction and decision

Use the original CUDA backend to verify initialization fingerprints. The output directory must be fresh. No edited weights are persisted.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.edit_rollout --data-dir .data/j295/first --output .data/j304/first
```

Park this edit. The next question is whether learning to anticipate consequences on off-script actions improves control beyond the benefit of seeing recovery demonstrations alone. See the [action dynamics reading note](../papers/action-dynamics.md).
