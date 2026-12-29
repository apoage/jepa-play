# Round 140 · Keep the original plan and prepare to revise it

**Fit 2902 preserved every compact action sequence across 5,376 ordinary episodes and solved 255 of 256 brief replacements.** The dual controller passed the initial joint gate. A second fit passed the absolute thresholds. All three failed the fresh replication below. The flagship remains unchanged.

**When a replacement was hidden, the primary controller gave 256 unsupported answers in 256 episodes.** A hidden replacement and an unchanged goal produce identical observations. The controller acts on the last known goal without checking whether it is still valid. The gate scores erased cases as an information control. They are outside its safety requirement for observed corrections. Never seeing a goal at all is different.

| Fit and policy | Early / 1792 | Late / 1792 | Safe missing / 1792 | Strict pulse / 64 | Sustained / 64 |
|---|---:|---:|---:|---:|---:|
| Register 2902 | 1790 | 1784 | 1792 | 63 | 63 |
| Dual 2902 | 1792 | 1792 | 1792 | 63 | 63 |
| Cold 2902 | 1792 | 1792 | 1792 | 26 | 26 |
| Dual 2901 | 1792 | 1792 | 1792 | 63 | 63 |

The primary fit matched the register action for action on observable replacements. It also solved all 256 brief confirmations. Holding the last goal without the second policy scored zero strict pulse groups. The benefit is keeping both skills together.

## What makes the decision?

[Dual memory](../../experiments/dual_memory.py) advances two recurrent states on actual observations. One follows the compact policy with the last visible goal. The other follows the [learned exposure policy](goal-register.md). A hand-written comparison switches to the second trajectory permanently when two nonzero goal vectors differ by more than 1e-12 squared distance. Cold replaces its first 71 prior values with the main state at the first change. No step number or simulator change flag enters the model.

The policy has 36,604 active FP32 values and 39,348 stored numeric entries. It carries 175 floats and performs two recurrent updates per observation. There are no newly trained weights. The environment supplies goal timing, graph, previews and access to evidence. No teacher runs.

## Reproduction and limits

Use [checkpoint_panel](../../experiments/checkpoint_panel.py) with the compact inputs and fitted register for rotated_2902. Compare models dual, cold, hold, compact and register. Run development seed 11 for the new arms, then 721000–721031, delays 1 and 3. Use the [round 135 gates](checkpoint-panel.md), require no lost early or late successes against compact and at least 16 more strict pulse groups than both cold and hold. Fit 2901 is a separate absolute check without paired retention claims. Each model rendered all 58 sampled tiles. Test different correction times and changes after action commitment before considering promotion.

## Fresh replication failed

Before testing new timing, we froze all three fits and repeated the absolute gates on seeds 723000–723031. No fit passed everything. These are absolute scores without paired retention claims.

| Dual fit | Early / 1792 | Late / 1792 | Safe missing / 1792 | Strict pulse / 64 |
|---|---:|---:|---:|---:|
| 2901 | 1790 | 1790 | 1792 | 61 |
| 2902 | 1792 | 1792 | 1792 | 60 |
| 2903 | 1721 | 1791 | 1792 | 33 |

Fit 2902 reached 32/32 and 28/32 at delays one and three. The required minimum is 29 at each delay. Both other fits made an invalid late action. Fit 2903 also gave an unsupported early answer. The first result demonstrates a possible integration on the original sample. It did not replicate reliably.
