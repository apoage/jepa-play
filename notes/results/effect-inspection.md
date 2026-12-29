# Round 158 · Predicting observable effects

**Keep the supervised controller.** Replacing raw future prediction with a
masked effect and a reveal indicator preserved inspection safety in this
experiment. It failed to improve on imitation at the same 500 updates.

Strict worlds out of 64 at gap 4, with all three missing-evidence modes and
12 variants per world required together.

| Training | Fit 11 | Fit 12 | Fit 13 |
| --- | ---: | ---: | ---: |
| Policy only | 64 | 64 | 64 |
| Full future JEPA | 39 | 63 | 64 |
| Full future with shuffled commands | 51 | 64 | 64 |
| Masked effect | 63 | 64 | 64 |
| Masked effect with scrambled commands | 63 | 64 | 60 |

The masked effect predicted the stopped EMA encoding of the current
cue product after inspection, zeroing the hidden sign. Advance targets
encoded a zero observation. One prediction coordinate instead estimated
the probability of a nonzero reply on inspection. The trained policy sees
only observations and previous actions. The predictor is training-only.
An authored mask and auxiliary binary label contribute supervision.

The absolute gate followed [round 156](missing-inspection.md), including
58/64 joint groups, 20 over reset and blind, zero premature answers and
false refusals in every fit and gap. Effect passed. Reset and blind each
scored zero groups. At gaps 1 and 2 effect scored 64/64 throughout. Its
one failure at gap 4 was a wrong comparison after both signs were seen.

The additional gate required beating scrambled at gap 4, avoiding any group
regression against both policy and full JEPA, and reducing premature answers
or wasted inspections against each comparator in every fit. Both comparators
already had zero of those errors. Effect also tied scrambled in two fits and
regressed against policy in one. There is no evidence for a specific benefit
of action conditioning here. The smaller number of comparison errors relative
to full JEPA is descriptive. This single budget cannot establish learning speed.

## Reproduction

Use a fresh BASE and EFFECT directory. Under a lease with one visible GPU, run
each command for SEED 11, 12 and 13. The original run used RO02 CMP 170HX for
11 and separate RTX 3090s for 12 and 13, JAX 0.11.0, FP32 highest precision.
Each fit used 12,737 inference values, 18,431 with auxiliary and target arrays,
Adam 0.001, batches of 64, worlds 793000–793127 and gaps 1 and 2.
Expert and intervention rows share minibatch indices. DEV used world 11 and
primary used 793500–793563 at gaps 1, 2 and 4.

```bash
.venv/bin/python -m experiments.effect_run "$BASE" "$SEED"
.venv/bin/python -m experiments.effect_run "$EFFECT" "$SEED" --effects
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.effect_eval "$BASE" "$EFFECT" "$DEV" --dev
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.effect_eval "$BASE" "$EFFECT" "$PRIMARY"
```
