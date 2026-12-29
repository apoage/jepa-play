# Round 186 · Change the goal and recover twice

The same [4,499-value planner](undo-move.md) used its correction twice, took a different second action when the goal changed and stopped in the requested arrangement. The weights remained frozen. The environment kept presenting noisy feedback at every move. It supplied the new goal after the first command and never indicated whether a move succeeded.

| Changed goal and two failed moves | 5 slots | 8 slots |
|---|---:|---:|
| Learned comparison | 256 / 256 | 256 / 256 |
| Authored identity comparison | 256 / 256 | 256 / 256 |
| No sensor contribution | 0 / 256 | 0 / 256 |
| Ignore new goal | 0 / 256 | 0 / 256 |
| Allow one correction | 0 / 256 | 0 / 256 |

Each row shows the count for **each** fit (11, 12, 13). They shared test arrangements. The learned model solved every case with the original goal as well as both clean cases, with zero wrong stops, missed reversions or spurious reversions. Every first command matched across conditions. In every joint case, the learned planner first diverged from its unchanged-goal counterpart on command two. An independent replay of the command tapes reconstructed physical positions and the final STOP and checked the recorded decisions against the margins.

The harness supplies the two possible outcomes, storage for the previous state, projection, read locations, timing and noise. The model chooses moves and STOP and scores which of its two states to keep. The authored comparison ties the trained one. No mechanism for inventing a third alternative is demonstrated. Object names are fixed labels using cached canonical vectors. There is no language generation or donor operation transfer here.

## Reproduce

Use the operators and heads from [round 184](undo-move.md) under `ROOT/ops/`, `ROOT/heads/` and its trained sensor matrices under `ROOT/undo/`. Prepare the canonical bank from the [alias inputs](../../experiments/alias_inputs.py) using `project(load(path)).reshape(32, 2, 32)[:, 0]` and save it as a NumPy array. Run `python -m experiments.replan ROOT BANK NEW_OUTPUT --dev` on one leased GPU, then repeat without `--dev` in a fresh output directory. JAX FP32 highest. Development uses seed 11, batch 16. Primary samples 256 ordered subsets of N distinct objects with seed 947500 + N. Noise is shared across conditions, standard deviation 0.02 and seed 947800 + N.

Rotate the initial contents one place left. In changed cases request two places left after the first command. In fault cases drop commands one and three. Allow N + 4 ticks including STOP. Require at least 99% correct STOP in every learned condition with no wrong stops, absent fault opportunities, missed or unnecessary reversions. Clean commands must match blinded operation. Require a 25 percentage point advantage over each impaired control in the joint case. Compare identity separately.

A second implementation written from the protocol alone matched all 120 combinations of fit, size, condition and controller. It also checked a stricter zero-timeout requirement. The learned planner had none. Recovery here is limited to the fixed failure schedule, two specified goal shifts and the tested sensor.
