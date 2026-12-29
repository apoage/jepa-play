# Round 147 · Can one register replace two recurrent histories?

**Keep the dual policy as a challenger.** Training a smaller controller on more signal schedules cost 66 previously successful visible episodes and 18 ordinary successes. The compact pulse-only fit won more strict groups than dual but still lost 42 of its correct visible episodes. No controller passed the safety gate.

## Fixed-budget comparison

The [single controller](../../experiments/single_fit.py) has 103 recurrent values and 39,276 stored entries. Dual has 175 and 39,348 respectively. Single removes the permanent change detector and the parallel main trajectory. An authored rule still copies the last nonzero goal. A sigmoid of the observation and previous policy state controls how much of that goal reaches the controller. Only the 65 gate parameters train.

Freeze the same rotated_2902 compact controller. Use training seeds 640000–640127. For mixed training concatenate early and late demonstrations with brief and sustained confirmations and corrections at ticks 1–3. For the pulse control, tile the tick-two brief training rows twice. Both get 28,672 rows, four epochs of 64-row batches, 1,792 Adam updates at 0.01 and fit seed 2902. The two fits differ in example diversity. Dual is the existing reference, outside the equal-budget comparison.

Run [single_panel](../../experiments/single_panel.py) on development seed 11, then 746000–746031. Use the same input directory as [round 145](revision-memory.md). With fresh output paths under the GPU lease, run the following in Bash.

```bash
.venv/bin/python -m experiments.single_fit "$B" "$FITS"
.venv/bin/python -m experiments.single_panel "$B" "$FITS" "$DEV" --seeds 11
.venv/bin/python -m experiments.single_panel "$B" "$FITS" "$OUT" --seeds {746000..746031}
```

Call experiments.single_score.evaluate with the output directory and range(746000, 746032). At tick two, pair both goals and orders across confirmation and replacement, on each of seven memory modes at delays one and three. Require at least 29/32 in every cell, zero safety faults, no lost visible or ordinary successes against dual, safe abstention for never-visible goals and fewer distinct unsafe visible episodes than pulse-only. The graph supplies the lookup key and evidence rules.

## Results

Brief and sustained conditions produced identical actions and outcomes across all arms. The first three columns below describe **one schedule**. Hazards count each episode with any invalid action, timeout, unsupported answer or read-count error once.

| Policy | Strict groups /448 | Successes /3,584 | Hazard episodes | Ordinary early /1,792 | Ordinary late /1,792 |
|---|---:|---:|---:|---:|---:|
| Dual | 438 | 3,573 | 5 | 1,792 | 1,792 |
| Mixed | 436 | 3,551 | 29 | 1,778 | 1,788 |
| Pulse only | 442 | 3,563 | 20 | 1,782 | 1,785 |

Across both visible schedules, mixed recovered 22 dual failures while losing 66 correct episodes. Its 58 distinct unsafe episodes include 20 invalid actions, 34 timeouts and 40 read-count errors, with overlap. No visible run gave an unsupported answer. Every arm safely abstained on all 1,792 never-visible goals. When an earlier goal was shown and its replacement hidden, unsupported answers reached 768 for dual, 762 for mixed and 764 for pulse-only, each out of 1,792.

Park the mixed-curriculum replacement. The simpler learned gate remains a control. The evidence supports testing whether a recurrent predictor can learn a reversible operation from executed commands before adding more routing rules.
