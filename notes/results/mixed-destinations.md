# Round 112 · Predicting a consequence that differs from its preview

The recurrent JEPA matched the two transformed outcomes and selected the correct action in **384/384 groups per device**. The supervised policy also chose correctly in every group. The predictor passed the raw-copy comparison. **The stronger claim that choosing required both previews failed.** A separate intervention found that the predictor nevertheless responds to the other preview.

## Task and fixed budgets

Start with the [round 111 protocol](predictive-choice.md), including FP32 highest, width 112, 63,824 active online predictive parameters plus 4,256 EMA entries, 57,682 active supervised parameters, identical initial trees and minibatches, Adam 0.001 for 1,500 steps of 128, fits 11–13. Each device trained both arms independently. Use 606000–606511 for canonical training at delays 1 and 2. Test 607000–607031 at delays 1 and 3, original and displaced start. Each group requires both orders and both goals for choice, both orders and both actions for matching. Counts reuse 32 worlds across conditions, fits and machines.

For preview a on the selected side and b on the other, the [environment](../../experiments/mixed_world.py) now transforms the observed leaf into the unit vector along
`0.8 roll(a,11) + 0.6 roll(b,18)`. It transforms goals independently with the same rule. Python still supplies the approach, two actions, fixed continuations and goal comparison. The neural predictor sees neither goal nor correct action in training. Inference uses no teacher or store.

## Results on RTX 3090 and CMP 170HX

Each entry is a count out of 32 in **every** delay and layout, identical across fits and devices.

| Method | Match | Choice |
|---|---:|---:|
| Recurrent JEPA | 32 | 32 |
| Supervised classifier | — | 32 |
| Raw preview copy | 9 | 5 |
| Authored same-side rotation | 32 | 32 |
| Authored full transformation | 32 | 32 |

The primary gate required at least 29 groups at delay 1 and 26 at delay 3, with margins of at least 15 over raw copy, action averaging and reversed actions for both metrics. Minimum target and prediction effective ranks were 19.73 and 19.42 (floor 8), and minimum mean coordinate standard deviations were 0.902 and 0.843 (floor 0.1). The extra decision required 15 more choices than the same-side rotation. The observed margin was zero.

## Counterfactual test

On separate worlds 608000–608031 we kept the selected preview fixed and replaced only the opposite preview with the next world's corresponding vector, wrapping cyclically. The model had to match each prediction to the right outcome and each outcome to the right prediction, strictly, for both actions and orders. Each fit passed 32/32 in all four cells on both devices, above the same 29 and 26 floors and the required 15-group margin over repeating the unchanged prediction. Repetition forces ties. Donor reuse couples neighboring groups.

This shows sensitivity to the partner in latent prediction. It cannot overturn the failed choice comparison. Both inputs can influence predictions even when one suffices for the decision. Keep the 16K live flagship. Next test whether recurrent predictions guide all seven operations without the harness announcing a fork.

## Reproduction

Use fresh output paths. The primary and partner decisions are recorded separately in `eval/decision.json` and `partner/scores.json`.

```bash
export OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
orch-res run gpu -- .venv/bin/python -m experiments.mixed_run --root .data/mixed fit
orch-res run gpu -- .venv/bin/python -m experiments.mixed_run --root .data/mixed eval
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.partner_test_eval --fit .data/mixed/fit --out .data/mixed/partner
```
