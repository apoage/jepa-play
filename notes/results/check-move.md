# Round 182 · Recovering after a move fails

The [planner](four-slots.md) can revise its next move after a failed exchange if given a fresh observation. **It failed to learn when the observation was necessary.** A fixed rule detected every failed command with zero extra reads. The trained gate, a shuffled fit and a gate with its sensor blinded all requested a new observation after every move.

| Slots | Failed first attempts / 512 | Reads on normal plans | Reads with the first move dropped | Fixed rule reads, normal / dropped |
|---|---:|---:|---:|---:|
| 3 | 345 | 438 | 783 | 0 / 345 |
| 5 | 380 | 838 | 1,218 | 0 / 380 |
| 8 | 384 | 1,491 | 1,875 | 0 / 384 |
| 16 | 384 | 3,381–3,385 | 3,765–3,769 | 0 / 384 |

The same three fits completed all 512 goals in every cell, including the 16-slot stress test, under either the learned or the fixed rule. Some goals already matched the start, so no move could fail. Without refresh, **none of the attempted failures** were recovered. Completion includes a correct STOP and allows an extra tick. It does not imply a shortest plan.

## Where the recovery came from

After a swap, the environment returns eight noisy projected coordinates for each affected slot. The harness computes mean squared disagreement with the planner's prediction. A two-value scalar gate can request the complete current state. The original controller chooses the next move from that refreshed state or its own forecast. The environment provides the affected addresses, the opportunity to check and a perfect full refresh on demand. The projection is fixed and costs 256 scalars if materialized. The model uses 4,437 active values including the new gate.

Training minimizes the expected cost of either accepting the prediction error or paying 0.1 for a fresh observation. The simulated world supplies the true distortion in training. In all three fits the learned decision threshold fell below zero. This always requests a read because the input is a squared error. The fixed rule requested a read for errors above 0.002. At eight slots it needed 384 reads across both conditions, compared with 3,366 for the learned gate.

Every fit through eight slots needed perfect completion and normal tape retention, no reads on normal commands, exactly one read for each actual drop, 40% fewer reads than always checking, and 25 percentage points more recovery than each of never checking, blinding the sensor and shuffling targets. Zero of nine conditions passed. Keep the scripted rule as a control and test whether predicting distortion directly changes the learned decision.

## Reproduce

Under the GPU lease, with fresh paths, run `python -m experiments.check_move_fit READERS` followed by `python -m experiments.check_move OPERATORS HEADS READERS OUT`, first with `--dev` and then with a new primary output directory. Use [round 170 operators](role-operator.md) and round 173 heads. JAX FP32 highest, seeds 11–13, Adam 0.03, batch 64, 1,500 steps, 512 unit-vector pairs, projection seed 923000, training seed 923001, shuffle seed 925001. Gaussian noise has standard deviation 0.02. Development uses seed 11, primary uses 925500 plus slot count for worlds and 925800 plus slot count for paired noise. The first attempted exchange silently has no effect in the perturbed condition. Budget is the slot count plus one, including STOP. No teacher or external fact store runs.

Independent replay verified the commands, stops and reads against the regenerated goals. In the learned arm, every attempted failure cost one extra move and one extra read relative to that world's normal plan.

A GPU replay with the shared evaluator reproduced every goal, action, read and count. The largest absolute change in a floating-point residual was 5.96 × 10⁻⁸. No decision changed.
