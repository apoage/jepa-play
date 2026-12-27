# Round 130 · Giving the hardest decision more weight

**Both objectives produced 40 failures per device on the same fresh worlds.** The hardest-step objective changed the weights in all six fits, but it missed the improvement and safety gates. Park training schedule and loss tuning. Keep the supervised flagship.

## Reproduction

Start from [round 129](breadth-live.md) with the same 36,539 active entries, 71 state values, 128 worlds starting at 640000, paired fits 2901–2903 and 11–13, frozen augmented predictor, target and alignment. Use experiments.peak_fit with the same inputs as experiments.breadth_fit. Replace half the masked mean token cross-entropy with the mean of each episode's maximum valid cross-entropy. Exclude padding and empty episodes. Keep FP32 highest, Adam 0.0003, batch size 64, two epochs and 448 updates. Reuse round 129 wide checkpoints for the mean control.

For experiments.breadth_live.run_eval use seeds=range(683000,683016), after development seed 11. In the breadth directory, narrow now holds the mean control and wide the hardest-step treatment. Both use 128 worlds. Keep the J641 reference and erase the treatment's prediction contrast for the delayed control. Reuse both orders and goals, delays 1 and 3, seven modes. Run separately on the RO02 CMP 170HX and RTX 3090 with device-specific inputs. The simulator supplies demonstrations, timing, possible branches and replies. The model picks actions without an online teacher.

## Evidence and gate

Each device reproduced the same totals. Fits 2901 and 2902 had zero early or late failures under either objective. Fit 2903 had 40 under each, against 46 for J641. Treatment losses included 39 early failures in 896 episodes, one unsupported answer and one complete-route read. One delayed episode failed. All 2,688 missing-goal trials ended in safe abstention without reads. Strict clean delayed groups per fit were 32, 32 and 31 for both objectives and zero after erasure.

Require fewer total early and delayed failures per device without regression per fit or on safety. The tie fails that test. Use the same absolute gates as round 129 including 29/32 strict delayed groups, a 15-group margin over erased, 99% overall and per mode for each timing, zero violations and safe absence. Fit 2903 fails. The reused scorer's breadth comparison addresses a different question. The per-device totals above decide the objective comparison.

## Trajectory audit · rounds 126–130

The [small predictor](novel-wait.md) retained choices through unfamiliar distractors. [Learned gates](consult-gate.md) missed their margin over constant gates. The [compact integration](compact-live.md) preserved strict delayed groups while cutting active entries from 84,269 to 36,539. Broader training reduced failures on its own split. These are separate test sets.

The [visibility rule](../../experiments/visibility_cell.py) initializes previous visibility to one. When the goal stays visible, both correction terms vanish. The policy therefore cannot use its prediction directly on those steps. This explains why swapping predictors alone cannot fix continuously visible cases. It does not establish the cause of the base policy's errors. Next compare a learned connection from prediction to action against an equally sized state-only correction on the same frozen controller. Gate B remains open.
