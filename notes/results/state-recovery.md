# Round 117 · Correcting recurrent state after a delayed choice

**The state correction improved late retrieval in every fit but failed the gate.** The strongest fit solved 20/32 strict clean groups on RTX and 18/32 on CMP, up from 1/32 on each device. The other fits solved just 3 and 2. All 2,688 early action traces per device matched the frozen controller exactly.

## Intervention

Freeze the [visibility policy](visibility-control.md) on each device, pairing J464 seeds 2901–2903 with J598 predictors 11–13 and their J621 normal maps. The [cell](../../experiments/resume_cell.py) selects the current action before changing state. On a goal visibility transition from absent to present, it adds a learned residual to the 32 base coordinates. The input combines the updated base state, observed goal, seven-way one-hot selected action and a constant. The visibility detector is authored. The 112 predictive coordinates and visibility bit are untouched. The controller now uses 86,573 active FP32 entries including 2,304 new weights, with 145 recurrent values.

[Fit](../../experiments/state_recovery_fit.py) on paired scripted trajectories from seeds 635000–635063, delays one and two, both orders and goals. Each of 512 pairs supplies the early minus late base state at reveal, before either trajectory can feed back a different fork action. Solve ridge regression with 0.1 added to the unnormalized Gram diagonal, FP32 highest. The shuffled control permutes target rows with JAX seed 635. Only the training procedure sees paired states. Inference uses one trajectory, no teacher and no action masks. The simulator supplies timing, observations, operations and memory replies.

## Decision and replay

Use [round 116](joint-goal-memory.md) gates on fresh seeds 636000–636015. Every fit must reach 99% overall and per mode, with no invalid actions, timeouts, unsupported answers or reads on complete routes. Require exact early action parity and at least 29/32 late clean groups, with gains of at least 15 over each of reversed and erased prediction, no correction and shuffled targets. Each group requires success for both orders and both goals at a given seed and delay (one or three). Devices reuse worlds.

| Device | Fit | Late successes /896 | Clean groups /32 | No correction | Shuffled |
|---|---|---:|---:|---:|---:|
| RTX 3090 | 2901 | 688 | 3 | 0 | 0 |
| RTX 3090 | 2902 | 873 | 20 | 1 | 2 |
| RTX 3090 | 2903 | 675 | 2 | 0 | 0 |
| CMP 170HX | 2901 | 688 | 3 | 0 | 0 |
| CMP 170HX | 2902 | 870 | 18 | 1 | 1 |
| CMP 170HX | 2903 | 675 | 2 | 0 | 0 |

Reversal and erasure solved zero strict clean groups throughout. On both devices the normal late runs produced no unsupported answers or timeouts. Fits 2901 and 2902 had five and one invalid episodes respectively. Fit 2903 made seven reads on complete routes. Early parity follows from the gating rule and preserves inherited errors. These results support a role for state at reveal, without establishing it as the sole cause of later failures.

## Reproduction

Use each device's own J464 treatment, J598 fit and J621 fit directories as BASE, PRED and FIT. Use fresh MAPS and EVAL directories. The [runner](../../experiments/state_recovery_eval.py) saves seven action logs and both control comparisons.

```sh
export JAX_DEFAULT_MATMUL_PRECISION=highest
python -m experiments.state_recovery_fit --base BASE --predictive PRED --fit FIT --out MAPS
python -m experiments.state_recovery_eval --base BASE --predictive PRED --fit FIT --maps MAPS --out EVAL
```

Keep the flagship unchanged. Next train the recurrent controller and predictive readout together on complete early and late memory trajectories.
