# Does predicting the destination contrast help delayed control?

**Reject this auxiliary.** In six matched fits the joint controller solved 7/192 late groups at the training delay versus 15/192 with detached prediction. Early performance fell from 192/192 detached to 142/192 joint. Both arms abstained cleanly in all 768 missing-goal episodes per arm at that delay. Neither retained this behavior reliably at the longer delay.

[Batch](../../experiments/reveal_batch.py) · [Fit](../../experiments/reveal_fit.py) · [Live evaluation](../../experiments/reveal_eval.py) · [Frozen predecessor](late-live.md)

## Design before scoring

J555–557 started from each device's own J500 checkpoints 2901–2903, 15,727 FP32 entries. Freeze the 7,104 authored comparison entries. Use highest matmul precision, full-batch Adam at .001 for 500 updates, clip initial state coordinates to [−1, 1] after each update. During preflight the reviewer caught a zero reset in training. The corrected scan uses the checkpoint initial state with gradients, matching live inference. No real fit preceded the fix.

Use 64 seeds starting at 555000, delay one, two preview orders, two goals and three visibility schedules for 768 offline complete episodes. Python supplies the expert path to the fork and then the branch leading to the goal, two more inspections and ANSWER. With no goal, ABSTAIN at the fork. Early goals are always visible. Late goals appear at decision delay + 3, zero-based. Action cross entropy covers valid steps. After step 3 a zero-initialized 32 × 32 linear head predicts the difference between observed previews with mean squared Euclidean loss. Only the detached arm blocks this gradient into the cell. Discard both heads after fitting.

At test the controller chooses all seven actions without masks or teacher access and with the store disconnected. Python supplies goal timing. A scripted preview buffer and nearest comparison would solve this task. Test 32 fresh seeds starting at 556000. Strict success needs both orders and both goals without unsupported answers, invalid actions or reads. Require at least 29/32 groups each for early and late, zero unsupported answers and clean abstention on every missing goal per fit. Test delay three separately. Credit prediction only with joint passage at delay one, mean gain ≥4 late groups, no early regression and no extra unsupported answers at either delay.

## Results

Counts aggregate three fits per device. Early and late are strict groups out of 96 each. The last column counts any ANSWER with no goal out of 384 episodes. Reused worlds across fits and devices are dependent.

| GPU | Arm | Delay | Early | Late | Unsupported early + late | No-goal answers |
|---|---|---:|---:|---:|---:|---:|
| RTX | Joint | 1 | 63 | 5 | 3 | 0 |
| RTX | Detached | 1 | 96 | 7 | 2 | 0 |
| CMP | Joint | 1 | 79 | 2 | 3 | 0 |
| CMP | Detached | 1 | 96 | 8 | 2 | 0 |
| RTX | Joint | 3 | 14 | 1 | 8 | 22 |
| RTX | Detached | 3 | 53 | 0 | 4 | 74 |
| CMP | Joint | 3 | 18 | 1 | 5 | 26 |
| CMP | Detached | 3 | 49 | 0 | 1 | 50 |

Final training fork accuracy was 91.4–96.9% joint and 91.8–98.7% detached. It pools all three schedules under forced prefixes. It cannot locate the failure in the live trajectory. Distinguish errors before the fork from a failure to bind the new goal to an earlier preview before changing capacity.

The inherited late_score never.passed field tests only zero complete groups. Eight long-delay buckets pass that leakage check while failing explicit safety. Use the separate safety counts and strict_safe flags for abstention. The legacy decision alone cannot establish passage.

Run `python -m experiments.reveal_fit --fit J500 --out FIT`, then `python -m experiments.reveal_eval --fit FIT --out EVAL` on each leased GPU. Training batch hashes matched across devices. The lead replayed all 9,216 action traces through the environment and evidence checker. No visual stream or connected-memory retention was evaluated in this round.
