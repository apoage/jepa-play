# Round 118 · Learning to retrieve after a delayed goal

**Two of three fits solved every early and late episode on both devices.** All three solved every strict clean late retrieval group. The third gave an unsupported early answer and made unnecessary reads on complete routes. The all-fit gate failed. Keep the 16K flagship unchanged.

## What learned

Start from each device's [visibility policy](visibility-control.md), pairing J464 seeds 2901–2903 with J598 predictors 11–13 and J621 normal maps. Jointly update the base and the 462-entry readout, keeping the 7,104 authored alignment entries and both JEPA and target encoders frozen. This updates 9,085 of 84,269 active entries. Recurrent width stays 145. This experiment omits the [state correction](state-recovery.md).

The [demonstrator](../../experiments/timing_batch.py) sees the original goal throughout. The policy sees either the original or delayed goal and receives feedback about previous actions. Scripted actions supply training targets. Evaluation uses the controller's own actions, including requests and stopping. Python supplies the two possible continuations, reveal schedule, authored visibility and comparison features, available operations and store responses. No teacher runs. This shows supervised integration of a frozen predictive signal in a synthetic task. It does not show that the model invented the operations or learned when the goal will arrive.

## Protocol

[Train](../../experiments/timing_fit.py) on 3,584 traces from 640000–640031, delays one and two, both orders and goals, seven memory modes, early and late goals. Use FP32 highest, Adam 0.0003, eight epochs, batches of 64, valid-step cross-entropy, NumPy permutations seeded by 10000 plus fit seed, initial state clipped to ±1. Evaluate final weights only.

[Replay](../../experiments/timing_eval.py) seeds 642000–642015, delays one and three. The late goal appears at decision delay + 3, counting from zero. Require 99% overall and per mode per fit and device for both timings, with no invalid actions, timeouts, unsupported answers or reads on complete routes. Require at least 29/32 clean late retrieval groups, with gains of at least 15 over each of reversed contrast, erased contrast and the original policy. A group requires both orders and both goals at a given seed and delay. The devices share test worlds.

## Results

Counts below hold separately on the RTX 3090 and CMP 170HX. The two success columns span all seven memory modes. Group counts cover clean retrieval only.

| Fit | Early /896 | Late /896 | Original late groups /32 | Trained late groups /32 |
|---|---:|---:|---:|---:|
| 2901 | 896 | 896 | 0 | 32 |
| 2902 | 896 | 896 | 3 | 32 |
| 2903 | 865 | 895 | 0 | 32 |

Reversing or erasing the predictive contrast yielded zero strict late groups for every trained fit. Original late episode successes were 619, 714 and 416 on RTX and 619, 716 and 416 on CMP. Fit 2903 made one complete-route read under each timing per device and one unsupported early answer. No trained normal runs timed out or took invalid actions. Check retention when the goal never appears before considering a release. This test did not measure expression.

## Reproduce

Use the matching device's J464 treatment, J598 fit and J621 fit directories as BASE, PRED and FIT. TRAINED and EVAL must be fresh directories.

```sh
export JAX_DEFAULT_MATMUL_PRECISION=highest
python -m experiments.timing_fit --base BASE --predictive PRED --fit FIT --out TRAINED
python -m experiments.timing_eval --base BASE --predictive PRED --fit FIT --trained TRAINED --out EVAL
```
