# Round 184 · A planner can reject a failed prediction and retry

The [four-slot planner](four-slots.md) recovered from a silent actuator miss without ever reading back the full state. A learned 8 × 8 matrix scored noisy observations against two possible states. All three fitted planners correctly retried all 1,686 missed actions in their primary tests. A hand-written identity matrix did equally well.

| Slots | Miss on first move | Miss on second move | Erroneous rollbacks | Correct stops per condition |
|---|---:|---:|---:|---:|
| 3 | 333 | 97 | 0 | 512 / 512 |
| 5 | 380 | 236 | 0 | 512 / 512 |
| 8 | 384 | 256 | 0 | 512 / 512 |
| 16, stress | 384 | 256 | 0 | 512 / 512 |

Each size used 512 new arrangements, repeated under normal operation and two distinct interventions. Some goals were already solved or needed only one move. Only actual misses count as recovery opportunities. Each fit used the same arrangements, so these counts do not multiply the independent sample size by three.

## What changed

[Predicting the cost of a read](distortion-fit.md) led to a read after every move. This time the controller kept its state from before the command alongside the predicted state. The actuator independently executed or dropped the command. The only feedback was eight noisy projected coordinates for each affected slot. When the evidence favored the previous state, the model retained it. The next policy step selected a new action without the environment undoing anything or providing a retry instruction. Each miss cost exactly one additional action. The episode ended only on STOP.

The trained update has 64 weights. Together with the frozen predictor and decision head the active model has 4,499 FP32 values (17,996 bytes). The fixed sensor projection adds 256 external values. Python supplies the two possible outcomes, affected locations, known projection, chance to reconsider after each action and retention of the previous state. There is only one possible failure in a run. A redirected action could leave both hypotheses wrong. This tests a specific form of belief revision. It does not show that the model invented alternatives or discovered how to organize a search.

## Controls

| Recovered primary attempts / 1,686 | Seed 11 | Seed 12 | Seed 13 |
|---|---:|---:|---:|
| Learned | 1,686 | 1,686 | 1,686 |
| Identity matrix | 1,686 | 1,686 | 1,686 |
| Initial random matrix | 497 | 194 | 904 |
| Shuffled observations | 424 | 225 | 243 |
| Blinded observation | 0 | 0 | 0 |

All fits had to preserve the blind planner's entire clean action sequence, solve every primary case through eight slots, roll back on every miss and never otherwise, and exceed each blind, random and shuffled control by at least 25 percentage points in pooled recovery. A control that failed to reach an eligible action received no recovery credit. The identity matrix is equivalent to choosing the closer candidate here because the two projected pairs are permutations. There is no learned advantage over that rule.

## Reproduce

Use the [round 170 operators](role-operator.md) and round 173 heads. On one leased GPU run `python -m experiments.undo_fit READERS`, then `python -m experiments.undo_move OPERATORS HEADS READERS OUT` with `--dev` first and a separate fresh OUT for primary. The three seeds 11–13 vary the initial matrix and minibatches. FP32 highest, Adam 0.03, batch 64, 1,500 steps. The fit predicts the stopped post-action pair by interpolating between the two states, using 512 unit Gaussian examples from seed 935001 and a sensor shuffle from 935002. No explicit rollback labels are used. Evaluation picks the higher score, accepting the prediction on a tie. Projection seed 923000, Gaussian noise standard deviation 0.02. Development uses 11. Primary seeds are 937500 plus slot count for worlds and 937800 plus slot count for paired noise. The command budget is slot count plus one, including STOP. No language teacher or fact store runs.
