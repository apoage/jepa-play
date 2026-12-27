# A shared vector write failed to bind a later goal

**Do not promote.** Across both devices the vector controller solved 1/192 late groups at delay one, below dense (7) and scrambled (2). All three solved zero late groups at delay three. The two devices repeat the same worlds and starts. These counts describe runs, not independent samples.

## Design and gate

[J570 cell](../../experiments/vector_cell.py) mixes a scalar-gated write into the existing 32 coordinates. Two dot products compare the prior state against the current observation and goal. The equal-size scramble rolls the goal one coordinate only in the second dot product. Both have 16,074 parameters including 7,104 frozen values. The unmodified dense controller has 15,727. This is a designed scaffold. A scripted buffer can retain a preview and compare it directly. A fixed side cannot satisfy both goal flips.

Each arm starts from J500 rotated policies 2901–2903 on Terminus RTX 3090 and RO02 CMP 170HX. Use FP32 highest, 500 full-batch Adam updates at 0.001, clipped initial state, frozen alignment rows and valid-step action cross-entropy. Python supplies supervised trajectories on seeds 570000–570063, delays one and two. The controller chooses every live action without teacher, store, candidate search or decoder. Seeds 571000–571031 test delays one and three. Each group requires both orders and goals. Goals match the preview leading to the target leaf. A missing goal requires explicit abstention without reads or invalid actions.

Predeclared for every vector fit and device, require at least 29/32 early and late groups at delay one, 26 at three, zero unsupported answers and timeouts, strict missing-goal safety and a late gain of at least 15 over each matched control at each delay. The [live scorer](../../experiments/live_contract.py) defaults to 29 at both delays. Apply the separate thresholds and gains to counts.

## Strict successes out of 96 per device

| Device | Arm | Early 1 | Late 1 | Early 3 | Late 3 | Late timeouts 1 / 3 |
|---|---|---:|---:|---:|---:|---:|
| RTX | Dense | 96 | 4 | 88 | 0 | 3 / 1 |
| RTX | Vector | 96 | 1 | 91 | 0 | 3 / 2 |
| RTX | Scramble | 96 | 0 | 91 | 0 | 4 / 2 |
| CMP | Dense | 96 | 3 | 89 | 0 | 3 / 1 |
| CMP | Vector | 96 | 0 | 91 | 0 | 4 / 1 |
| CMP | Scramble | 96 | 2 | 92 | 0 | 4 / 1 |

Every missing-goal episode passed (4,608 total). Only RTX dense gave unsupported answers, two late at delay three. Vector early delay-three scores were 29, 30 and 32 on each device. Vector training accuracy of 98.2–98.6% averages over all valid actions and conceals the failed branch decision. These data cannot distinguish a weak write from an unused comparison. They do not establish that the model lacks capacity.

Run `python -m experiments.vector_fit --fit REVERSE --out FIT` then `python -m experiments.vector_eval --fit FIT --out EVAL` under the GPU lease. Both runs shared batch hash `c8f15c9579904c907da4d776e679645e82117e669955fd3693ba196ec3b9e17a`. All 13,824 episodes passed replay and score checks.

## Trajectory audit through round 105

Rounds 101 and 104 reject [inverse pooling](inverse-meaning.md) and [context matching](sense-operation.md) as transfer gates. Neither measured a transferred operation. Rounds 102–103 localized delayed control failure to the fork and showed that auxiliary prediction alone did not repair it. Round 105 preserves early and absent-goal behavior but adds no reliable delayed control. Park further loss and gate tuning here. Next require an authored recurrent witness that a retained preview can causally change the live choice under a later goal. Check reversal and erasure before asking learning to replace that mechanism. Keep the donor investigation separate. No claim of autonomous planning, connected-memory retention or visual integration follows.
