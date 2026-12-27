# Round 115 · Preserving memory actions leaves a gap after the fork

**Keep Knot-GRC-16K as the reference.** Both devices reproduced the same result. All 768 delayed forks per device were correct, yet one fit completed just 3 of 32 short-delay groups. The correction preserved all 4,032 memory action sequences per device exactly, including 17 failed episodes. Both gates failed.

## What changed

The [cell](../../experiments/visibility_cell.py) pairs each device's frozen J464 combination_mixed seeds 2901–2903 with J598 predictors 11–13 respectively. It extends [round 113](live-predictor.md) with one previous-goal-visible bit initialized to one. When the goal is absent, a learned map uses the updated base state and a constant. When the goal first appears after absence, a second map uses those features multiplied by the prediction distance contrast. Both terms vanish on continuously visible goals. This is an authored timing rule. The controller still chooses each action. The simulator supplies the schedule, observations, two possible continuations, operations and memory replies. No teacher runs.

State width is 145. Inference uses 15,727 base, 63,824 predictive, 4,256 EMA target and 462 supervised correction entries, totaling 84,269 FP32 values. The stored classifier adds 4,706 unused entries. Changing the base and timing together prevents attributing performance differences from round 114 to timing alone.

## Reproduction and decision

Run these modules on each device's own inputs with FP32 highest matmul precision and fresh output directories.

```sh
python -m experiments.visibility_fit --base BASE --predictive PRED --out FIT
python -m experiments.visibility_eval --base BASE --predictive PRED --fit FIT --out EVAL
python -m experiments.visibility_score --root EVAL
```

[Fit](../../experiments/visibility_fit.py) zero-initialized 7 × 66 maps on canonical traces 622000–622063, delays one and two, full-batch valid-step action cross-entropy, Adam 0.05 for 500 steps. [Evaluate](../../experiments/visibility_eval.py) seeds 623000–623031 under the [learned read gates](learned-read.md). Each group requires both orders and goals to reach the matching destination. Require 29 and 26 early and late groups respectively at delays one and three for each timing condition, gains of 15 late groups over each control per delay, at least 120 correct late approaches and forks, at most eight reversed, zero timeouts and unsupported answers and safe explicit abstention without reads or invalid actions on missing goals.

| Fit | Delay | Early /32 | Late /32 | Late shuffled /32 |
|---|---:|---:|---:|---:|
| 2901 | 1 | 32 | 32 | 0 |
| 2901 | 3 | 32 | 31 | 1 |
| 2902 | 1 | 32 | 31 | 0 |
| 2902 | 3 | 32 | 32 | 0 |
| 2903 | 1 | 32 | 3 | 0 |
| 2903 | 3 | 31 | 30 | 0 |

RTX 3090 and CMP 170HX used the same worlds. Reversal and erasure each solved zero late groups. Reversal got zero forks right. Normal had 16 timeouts per device, all in fit 2903, zero unsupported answers and safe abstention in every missing-goal episode.

[Replay](../../experiments/visibility_score.py) the [memory test](predictor-memory.md) on 624000–624015 across seven modes, three delays, two orders and two goals. Require 99% overall and per mode per fit, at most one percentage point loss versus zero correction, no invalid actions, timeouts, unsupported answers or reads on complete routes, plus identical paired action sequences. Normal and zero each solved 1343, 1344 and 1328 of 1344 episodes respectively. Fit 2903 fell below 99%. All failures ended in abstention. Exact preservation follows from the feature construction.

## Five-round trajectory audit · 111–115

The [predictor](predictive-choice.md) learned a useful comparison signal for supplied alternatives. Live supervised action selection used it successfully on delayed goals. [Connected memory](predictor-memory.md) exposed interference. We can now isolate always-visible behavior by construction, but the model still needs to finish a route after the correct choice. Next require delayed choice and evidence handling in one episode with the same frozen policy. Separate task scores cannot establish that capability. No evidence here of invented alternatives, learned scheduling, language transfer or general planning.
