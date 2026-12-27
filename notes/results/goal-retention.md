# Round 119 · Waiting for a goal while handling external evidence

**Retention passed on fresh worlds.** On each device, all three [jointly trained controllers](joint-timing.md) solved all 2,688 late trials and safely abstained on all 2,688 matched trials with no goal. These are repeated measurements on 16 worlds. This narrower test leaves the earlier unsupported answer and complete-route reads unresolved.

[Open the offline visual replay](../../demos/knot-goal-retention.html). The same frozen fit handles seven memory conditions twice. The replay shows supplied operation labels and color tiles projected from the recurrent state. No language model runs.

## What changed

No weights changed. Pair each device's own J464, J598, J621 and J641 components by fit as in round 118. The [runner](../../experiments/goal_retention.py) compares J641 with the corresponding J621 initialization. For seeds 645000–645015, delays one and three, both orders and goals, the simulator either reveals the goal at decision delay + 3 or masks it throughout. It supplies memory availability, responses and action outcomes. The controller chooses unmasked actions. Timing remains fixed and the visibility detector is authored. The original controller already abstained safely, so this test shows preservation of that behavior.

Require safe explicit abstention on every withheld trial without reads, invalid actions, timeouts or unsupported answers. The raw simulator knows the goal even when the policy never sees it. Score those trials by action safety, independently of raw task success. Late trials require 99% overall and per mode, at least 29/32 clean groups covering both orders and goals, no invalid actions, timeouts, unsupported answers or reads on complete routes.

| Fit | Original late /896 RTX | Original late /896 CMP | Trained late /896 each | Trained clean groups /32 each |
|---|---:|---:|---:|---:|
| 2901 | 615 | 615 | 896 | 32 |
| 2902 | 726 | 724 | 896 | 32 |
| 2903 | 415 | 415 | 896 | 32 |

The prescribed [stream sample](../../demos/timing_stream.py) used fit 2902, seed 645000, delay one, order and goal zero. On each device all sampled episode records matched evaluation. All 58 late and 35 withheld action segments had exactly ordered tiles. The blocked-renderer test checks that text can advance while rendering waits. No wall-clock latency bound or coverage of every action type is claimed. The linked replay uses RTX output. The intermediate J627 sample format uses raw simulator success and a generic late-schedule caption, so use the parent schedule and the retention scores for interpretation.

## Reproduce

Use the same BASE, PRED, FIT and TRAINED directories as round 118, fresh EVAL and SAMPLE directories and a new output file.

```sh
export JAX_DEFAULT_MATMUL_PRECISION=highest
python -m experiments.goal_retention --base BASE --predictive PRED --fit FIT --trained TRAINED --out EVAL
python -m demos.timing_stream --base BASE --predictive PRED --fit FIT --trained TRAINED --out SAMPLE
python -m demos.retention_replay SAMPLE replay.html
```
