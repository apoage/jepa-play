# Round 135 · Can one checkpoint retain the earlier skills?

**No candidate passed the combined test.** The register followed brief corrections but lost 33 early successes. Keep the 15,727-parameter flagship and the compact comparison checkpoint intact.

| Frozen fit 2902 | Early successes | Late successes | Safe abstentions without a goal | Strict pulse groups |
|---|---:|---:|---:|---:|
| Flagship | 1792 | 797 | 202 | 0 |
| Compact | 1792 | 1792 | 1792 | 0 |
| Register | 1759 | 1789 | 1792 | 61 |

Each timing has 1,792 episodes. Each of 64 pulse groups requires both orders, both goals and both confirmation and revision. Sustained counts matched pulse counts. All three scored zero strict groups when the correction was erased. Identical observations can hide different goals.

The [panel](../../experiments/checkpoint_panel.py) used development seed 11 and fresh seeds 701000–701031, delays 1 and 3, seven evidence modes, plus the separate [pulse protocol](goal-pulse.md). One unchanged bundle per row. Require the original pulse gates, at least 99% overall and per visible timing and mode, no lost early successes, clean missing-goal abstention, no unsupported answers, invalid actions, timeouts or complete-route reads, stable identity and complete sampled visuals. The register had ten invalid actions and eight timeouts early, two timeouts and one complete-route read late. Each model rendered all 58 sampled tiles.

Active/stored FP32 entries were 15,727/15,727, 36,539/39,179 and 36,604/39,276 respectively. State widths were 32, 71 and 103. Rotating all models across one CMP 170HX and two RTX 3090s preserved development actions and parameter digests. Warm median decision times ranged from 0.11–0.17, 0.21–0.23 and 0.21–0.25 ms respectively. These short probes do not establish throughput.

## Trajectory audit · 131–135

The compact bridge preserved early decisions and supported delayed ones. The disappearing-goal test exposed a memory gap. An authored register with 65 learned exposure weights recovered much of that skill at a measurable retention cost. Python still supplies the world, previews, goal schedule and scoring. No teacher runs. The next architectural decision is how to let memory influence action while protecting the existing visible-goal policy. Require the same joint test before promotion and test transfer outside this graph family separately.
