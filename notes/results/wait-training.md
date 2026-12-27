# Round 124 · Longer memory at the same parameter count

**The 16,094-entry JEPA passed both extended waits after two extra neutral observations in part of training.** On each device the gain was 21 strict choices out of 192 for repeated observations and 16 for alternating observations. The standard test lost one choice out of 384. This is a standalone predictor, distinct from the 16K supervised controller.

## What changed

Use the [round 120](predictive-scaling.md) width-38 model, fits 11–13 and training seeds 649000–649127. Preserve the 4,256-entry EMA target, batch streams, arms, FP32 highest, Adam 0.001, 1,500 updates of 128 and canonical layout. For delay two, append two active copies of the final neutral observation. Delay one stays unchanged with masked padding. This increases recurrent computation per batch. It adds no parameters or distinct worlds.

Freeze final weights. On 664000–664031 evaluate both layouts, orders, goals and base delays 1 and 3. At delay three, either leave the history unchanged, repeat the final neutral observation eight times or alternate the last two neutral observations four times. Keep all eight steps active. Short-delay output controls stayed unchanged within tolerance. The approach, action candidates and comparison to a supplied goal remain external. No teacher or external store runs.

## Paired results

Counts out of 192 at delay three across three fits, two layouts and 32 shared worlds. Original → augmented. RTX 3090 and CMP 170HX gave identical totals.

| History | JEPA match | JEPA choice | Supervised choice |
|---|---:|---:|---:|
| Original | 192 → 187 | 192 → 191 | 167 → 166 |
| Repeat | 152 → 181 | 167 → 188 | 110 → 157 |
| Alternate | 158 → 181 | 173 → 189 | 111 → 155 |

Each augmented fit had to pass every [predictive gate](predictive-choice.md) in all three conditions. Each device also needed eight additional strict choices per extended condition at delay three and at most three lost choices over both base delays. All criteria passed. The supervised gains show the training change helps another learning objective too. Neither wait introduces a new vector. Test unrelated observations before relying on this result in the controller.

## Reproduce

Use the corresponding original grid for each device under its GPU lease. Use a fresh output root.

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
for stage in fit eval; do
  python -m experiments.predictive_wait_run --grid .data/scaling --root .data/augmented-wait --stage "$stage" || exit 1
done
```
