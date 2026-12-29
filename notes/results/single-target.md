# Round 138 · Predicting one destination at a time

Can an action predictor trained on individual destinations follow a standalone goal code? The [earlier comparison](name-choice.md) used targets that depended on the other destination. Here both the future and goal are individual leaf vectors. All training worlds remain synthetic. No lexical examples enter fitting.

## Protocol

Keep widths 38, 112 and 256, seeds 11–13, JEPA and supervised objectives, 128 worlds starting at 649000, 1,500 Adam updates of 128 examples, learning rate 0.001 and FP32 highest. Compare batch index hashes with the original mixed runs. Use the existing synthetic gate on 713000–713031 including reversed actions and collapse checks. For every fit at a width require at least 82 exact and 69 alternate groups of 92, alternate at least 23 above each shuffled and random control, and exact at least 23 above the paired mixed fit. Keep direct cosine as the simpler baseline. The 23 name pairs are familiar from round 136.

Run each width under its own GPU lease or as separate device processes in one exclusive allocation. Use a fresh output directory and the same four numeric inputs prepared with [name_world](../../experiments/name_world.py). The lexical choice scorer uses the goals and predictions. Its stored future vectors do not determine the choice.

```python
from pathlib import Path
from experiments import name_choice, predictive_eval, predictive_world, scale_run

width = 112
root = Path("single")
scale_run.run_cell(root, width=width, worlds=128, stage="fit", world=predictive_world)
cell = root / f"w{width}_n128"
predictive_eval.evaluate_fit(cell / "fit", cell / "eval",
                             test_seeds=tuple(range(713000, 713032)),
                             world=predictive_world)
name_choice.evaluate(Path("data"), root, cell / "names", widths=(width,))
```

## Results

**Every single-target JEPA fit reached 92/92 on identical spellings, up from 0–6 for the mixed-target recipe.** Reversing the predicted actions gave zero exact groups. All widths passed the synthetic gate. None reached the alternate-spelling threshold.

| Width | JEPA alternate, seeds 11 / 12 / 13 | Shuffled | Random | Supervised exact | Supervised alternate |
|---|---|---|---|---|---|
| 38 | 33 / 36 / 16 | 1 / 6 / 6 | 7 / 10 / 8 | 54 / 48 / 42 | 4 / 4 / 13 |
| 112 | 46 / 34 / 18 | 4 / 14 / 3 | 22 / 23 / 16 | 62 / 69 / 53 | 7 / 15 / 13 |
| 256 | 29 / 27 / 19 | 5 / 11 / 7 | 17 / 16 / 18 | 81 / 65 / 63 | 13 / 24 / 19 |

All 18 fits used the original batch indices. Width 256 ran on a CMP 170HX and the others on RTX 3090s. Direct cosine matched all exact groups and 36 alternate groups. Changing the training target recovered the ability to match identical input codes. There is no consistent advantage over cosine on new spellings. Python still supplied both actions and compared their predicted consequences. This is neither lexical training nor evidence of autonomous reasoning.
