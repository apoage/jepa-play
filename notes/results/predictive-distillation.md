# Round 121 · Does a wider predictive teacher save training worlds?

**No gain under the declared test.** The 16,094-entry student made 30/384 strict choices with aligned teacher geometry and 30/384 without it. Shuffling the teacher rows gave 39/384. Neither the equal total nor three seeds establish equivalence. The donor itself missed one matching floor despite 382/384 correct choices.

## Paired results

Counts per fit out of 128, in order 11, 12, 13. Both device runs produced the same counts. These groups reuse 32 worlds across two delays and two layouts.

| Training signal | Strict matches | Strict choices |
|---|---|---|
| Plain | 17, 14, 3 | 13, 12, 5 |
| Aligned | 19, 9, 9 | 17, 7, 6 |
| Shuffled | 21, 16, 9 | 20, 12, 7 |
| Frozen donor | 128, 127, 124 | 128, 127, 127 |

The donor and aligned student both had to pass every [predictive gate](predictive-choice.md). Donor fit 13 matched 28/32 at delay one in the displaced layout, below 29. Each aligned fit also needed eight additional choices against each control and no match regression against plain. Choice changes versus plain were +4, −5 and +1. All three lost to shuffled. This gives no reason to adopt this loss. The result concerns predictive geometry transfer within Knot. Glimmer and language transfer remain separate questions.

## Reproduction and attribution

Start with the paired [round 120 grid](predictive-scaling.md) for each device. Use its width-38, 32-world plain model and width-256, 128-world donor with matching seeds. The donor saw 96 additional worlds. Precompute its two predictions per training row only. Add weight-one mean squared error between the pairwise Gram matrices of normalized predictions to the original JEPA loss. The control permutes rows with JAX key 653 preserving action pairs. Both arms pay for donor predictions and a 256 by 256 comparison per 128-row training batch. No equal-FLOP claim or direct comparison of combined and plain losses.

Keep the same 1,500 Adam updates, learning rate 0.001, FP32 highest, seeds 649000–649031, canonical layout and delays 1 and 2. Use 654000–654031 for evaluation at delays 1 and 3 and both layouts. The simulator supplies the approach and action candidates. The evaluator compares predictions with goals. Student inference uses neither donor nor external memory.

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
for stage in fit eval; do
  python -m experiments.distill_run --grid .data/scaling --root .data/distillation --stage "$stage" || exit 1
done
```
