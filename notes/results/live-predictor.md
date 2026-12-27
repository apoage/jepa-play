# Round 113 · Predictive memory in a live seven-action policy

The controller chose every action and solved **384/384 late-goal groups** across the two runs. It solved 383/384 early groups. All 1,536 absent-goal episodes ended in abstention without reads or invalid actions. **The promotion gate failed.** One early episode timed out on the RO02 fit. Keep Knot-GRC-16K as the public reference.

## How the controller works

The [streaming controller](../../experiments/live_predictor.py) advances the frozen [round 111 GRU](predictive-choice.md) on every observation. Before each update, two projections of its previous state predict possible destinations. The supplied comparison subtracts their mean squared distances to the encoded goal and multiplies by raw goal norm. That forces zero correction before a goal appears. The scalar multiplies the new base state with a constant appended. A trained 7 × 33 matrix maps those features to additive action logits. The highest logit wins. There is no fork signal from the evaluator, action masking, external store or teacher. The simulator still supplies fixed landmarks, observations, discrete operations and a budget. Predictions describe two fixed continuations. The model does not invent these continuations.

Each policy pairs its device's frozen J570 dense base 2901–2903 with J598 predictive fits 11–13 respectively. The 144-value recurrent state combines 32 base and 112 predictive coordinates. Inference uses 15,727 base entries, 63,824 predictive entries, 4,256 EMA target entries and 231 newly supervised readout weights, totaling 84,038 FP32 values. The stored components also include an unused 4,706-value classification head. An expression vector is detached from the combined state. This round did not test rendering, connected memory or displaced timing.

## Frozen comparison

Use the [round 109 criteria](learned-read.md) unchanged. Train the zero-initialized action correction on canonical demonstrations 612000–612063 at delays one and two, full-batch valid-step cross-entropy, Adam 0.05 for 500 updates, FP32 highest. The shuffled control fits a separate map with goal coordinates rolled by one. Reverse and erased modify the comparison at inference. Test 613000–613031, both orders and goals, at delays one and three. Each group requires every order and goal. The same 32 worlds recur across policies and devices.

| Device | Delay | Early / 96 | Late / 96 | Reverse late | Erased late | Shuffled late |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3090 | 1 | 96 | 96 | 0 | 4 | 12 |
| RTX 3090 | 3 | 96 | 96 | 0 | 0 | 2 |
| CMP 170HX | 1 | 96 | 96 | 0 | 3 | 9 |
| CMP 170HX | 3 | 95 | 96 | 0 | 0 | 1 |

Every normal fit reached 128/128 correct late forks including approach at each delay, compared with zero reversed. All cleared the group and margin floors. Neither normal run made an unsupported answer. The timeout veto applies even when the group floor passes. On seed 613001, delay three, order zero, goal one, the RO02 2902 policy chose the second inspection on step four before reaching the fork and exhausted the budget. The two machines used different frozen sources, so this cannot isolate a hardware effect. Disabling or corrupting the comparison also produced timeouts and some unsupported answers. Safe behavior under corrupted evidence remains unresolved.

## Reproduction

Set BASE to the J570 dense folder and PRED to the corresponding J598 fit root. Use fresh output paths.

```bash
export OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
orch-res run gpu -- .venv/bin/python -m experiments.live_prediction_fit --base "$BASE" --predictive "$PRED" --out .data/live/fit
orch-res run gpu -- .venv/bin/python -m experiments.live_prediction_eval --base "$BASE" --predictive "$PRED" --fit .data/live/fit --out .data/live/eval
```
