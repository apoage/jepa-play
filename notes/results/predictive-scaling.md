# Round 120 · How much experience does the predictor need?

All three recurrent JEPAs passed the [transformed destination](mixed-destinations.md) test with 128 distinct training worlds. None passed with 32. The 63,824-entry predictor chose correctly in 384/384 strict groups at the larger budget. Its supervised counterpart achieved 318/384. This is a comparison of training recipes at equal width and updates. The active parameter counts, losses and computational costs differ.

Each device independently produced these totals out of 384. A group requires both orders and both goals for choice or both orders and both actions for matching. The 32 test worlds repeat across four conditions and three fits. Replicating on two GPUs checks implementation stability using the same seeds.

| Width | Worlds | JEPA match | JEPA choice | Supervised choice | JEPA gate |
|---:|---:|---:|---:|---:|---|
|38|32|33|24|54|Fail|
|38|128|378|379|322|Pass|
|112|32|115|120|113|Fail|
|112|128|384|384|318|Pass|
|256|32|164|149|145|Fail|
|256|128|381|384|321|Pass|

The predeclared scaling criterion required width 256 to pass both budgets while width 112 failed at 32, on both devices. Compression required width 38 to pass both budgets on both devices. **Both claims failed.** Wider predictors made more correct low-budget choices, but the experiment cannot establish the minimum number of worlds needed or equivalence across sizes. Retain width 112 for integration and test longer delays before choosing a smaller predictor.

## What learned

The context encoder and recurrent state predict each action's outcome against an EMA target with SIGReg. The supervised arm learns choice by cross-entropy. Python supplies the approach, possible actions, continuations and goal comparison. Same-side rotation alone can solve the earlier version of this task. No claim of independent planning, dependence on both previews or LLM transfer. No teacher or external store runs.

| Width | Online JEPA | EMA | Active supervised | Stored entries per fit including idle heads |
|---:|---:|---:|---:|---:|
|38|16,094|4,256|14,688|22,688|
|112|63,824|4,256|57,682|72,786|
|256|250,880|4,256|235,522|264,450|

## Reproduce

On each leased GPU (RTX 3090 and CMP 170HX), use a fresh root. Train on consecutive seeds from 649000, canonical layout with delays 1 and 2. Test 650000–650031 at delays 1 and 3 and both layouts. Fits 11–13 use FP32 highest, Adam 0.001, 1,500 updates of 128, paired batch streams, final weights only. Apply the [original gates](predictive-choice.md) to each JEPA fit including action controls and collapse checks. Supervised results use its classifier only.

```bash
set -e
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
for stage in fit eval; do
  for width in 38 112 256; do
    for worlds in 32 128; do
      python -m experiments.scale_run --root .data/scaling --width "$width" --worlds "$worlds" --stage "$stage"
    done
  done
done
python -m experiments.scale_score --root .data/scaling
```
