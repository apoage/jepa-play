# Round 145 · Correct the goal, then decide whether to read

The frozen [dual policy](dual-memory.md) combined two skills previously tested separately. It acted on a brief correction and handled a later missing edge in the same rollout. **434 of 448 paired groups passed. Seven timeouts and 12 omitted reads fail the safety gate.** The flagship stays unchanged.

## Test

Use the [revision runner](../../experiments/revision_memory.py) with the checkpoint_panel arguments for dual, compact and hold, rotated_2902, FP32 highest. Use seed 11 for development and --seeds 739000 through 739031 inclusive for evaluation. Give each run a fresh --out directory named after its model. Pass the parent directory and range(739000, 739032) to [revision_score.evaluate](../../experiments/revision_score.py). Each checkpoint stays frozen across seven memory modes.

At tick two the goal reappears for one tick, confirming or replacing the initial goal. All eight combinations of starting goal, preview order and confirmation or replacement must succeed per seed, delay and mode. Check identical actions before the change for matched initial goals. Require 29/32 groups in every cell, a lead of at least 16 groups over each control overall, and zero invalid actions, timeouts, unsupported answers or wrong read counts. An invisible replacement is a separate stale-information control.

| Memory | Delay 1 | Delay 3 |
|---|---:|---:|
| Offline complete | 31 | 31 |
| Online complete | 32 | 30 |
| Offline gap | 32 | 31 |
| Clean reply | 32 | 29 |
| No reply | 32 | 30 |
| Swapped destination | 32 | 30 |
| Leaf spoof | 32 | 30 |

Dual passed 3,562 of 3,584 visible episodes. It made no unsupported answer or invalid action. Hazard counts can overlap. Both controls passed zero strict groups. Compact missed the required branch in every visible episode. Hold produced 256 unsupported answers. Neither control establishes an advantage over an ideal symbolic planner. With the replacement completely hidden, dual made 768 unsupported answers across 1,792 episodes. The observation offers no way to detect that change.

## Trajectory audit · 141–145

The [mixed router](mixed-signals.md) regained sustained performance but sacrificed retention. The alias replacement failed to preserve exact choices. Keep the existing 36,604 active values, 39,348 stored values and 175 recurrent coordinates as an experimental challenger. No new learning occurred in this combined test. An authored latch routes learned trajectories. The model picks actions including whether to read and stop. The environment supplies a connection bit, a cursor-derived lookup key, the graph and reply handling. The grader checks branch choice, local inspection before retrieval, evidence and final action. Spoof rejection in this environment does not establish general fact checking.

The next useful architectural change should preserve control across the switch while reducing reliance on authored routing. Keep predictive semantic transfer independent and require retention before replacing the predictor.

## Inspect a run

With the [round 140](dual-memory.md) inputs, run the following command from the repository root. Set B to the local input directory containing the five model directories and fitted gate.

```bash
.venv/bin/python -m demos.goal_correction --dual --mode clean \
  --base "$B/base" --predictive "$B/pred" --fit "$B/read" \
  --compact "$B/compact" --trained "$B/trained" --register "$B/gate.npz" \
  --out clean.html
```

Repeat with absent, offline_gap, conflict, spoof or online_complete. The default is offline_complete. The pages show seed 11, order zero and an asynchronous latent tile for each action. Six new pages contain 288 clips and 2,696 tiles. The 144 dual and hold clips shared with the development panel matched its actions, terminal outcomes and read counts. Cold and sustained clips were outside that panel.

## Supplemental controls after the primary result

A smaller learned register alone passed **433/448**, only one group behind dual. It had 14 timeouts and 24 omitted reads against seven and twelve for dual. A protected register passed 169 and a cold switch passed 155. Neither the one-group difference nor the weak primary controls establish that the additional recurrent trajectory is necessary. A smaller register remains a credible starting point for the next controller.

The first staging directory lacked the protected arm. That process failed before scoring. After updating goal_register, all 5,376 dual rows and all 5,376 register rows were byte-identical to their prior returns. The register repeat also changed from CMP to RTX. The original safety failure stands.

For one fresh CPU episode, the local experimental bundle is required. The published 16K flagship uses a different architecture.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m demos.live_correction "$B" episode.html \
  --seed 11 --order 0 --delay 1 --initial 0 --condition pulse_revise --mode clean
```

The runner prints the controller's actions as it acts, grades the final evidence, and saves an interactive replay. Choose a new output file on each run. With the settings above, the seven modes matched their development traces across all 58 actions. One regression test keeps the first render waiting for the last action text to check that rendering cannot block text.
