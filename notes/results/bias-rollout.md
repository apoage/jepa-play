# J283 · A global action bias helps delayed choices but misses the joint gate

**Reject the global edit for deployment.** The edit recovered 33 long-delay
quartets and lost none across the three fits. Fit 2502 lost two familiar
delay-one quartets (3.125 percentage points). Fit 2501 remained below
90% on the earlier task, exactly where it started. Keep the original
checkpoints and investigate how the controller responds to missing evidence.

Every entry below is a count out of 64 groups. Preview groups require
all four cases, earlier groups all eight. Within each fit the original,
edited and reverse policies see the same worlds. Across fits the worlds
also repeat, so pooled counts are descriptive.

| Fit | Long original → edited | Long reverse | Delay 1 original → edited | Delay 2 original → edited | Earlier original → edited |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2501 | 52 → 60 | 35 | 64 → 64 | 64 → 64 | 51 → 51 |
| 2502 | 37 → 60 | 5 | 64 → 62 | 64 → 64 | 63 → 64 |
| 2503 | 56 → 58 | 54 | 64 → 64 | 64 → 64 | 64 → 63 |

## Attribution and controls

This is feedback-assisted editing of [imitation-trained weights](joint-route.md).
Take each [J282](retained-evidence.md) midpoint t from labeled calibration
seed 3101 only. Subtract t/2 from the INSPECT_0 output bias and add t/2
to INSPECT_1 in a fresh FP32 copy. Reverse uses −t. No other entries change
in the 15,694-entry cell. The edit applies at every step. The controller
executes its own resulting choices, including stopping and returning.
There is no runtime threshold, fork detector or second policy call.

Before scoring we required each edited condition to reach 90% in every
fit, no drop above two percentage points at familiar delays or on earlier
graphs, no long-delay regression per fit, and a pooled long-delay gain
of at least five points over both original and reverse. Script must be
perfect, both fixed sides must achieve half of episodes and zero order
pairs, and edits must be isolated. All controls passed. Long-delay counts
were 145/192 original, 178/192 edited and 94/192 reverse. A separate
RO02 CPU replay checked all 14,336 episode scores across 112,751 operations.
See [metrics, edit checks and paired counts](bias-rollout.json).

## Reproduce

Use the original J280 frozen checkpoints. The runner uses preview seed
3201 at delays one to three and earlier seed 3202. Use fresh output paths.

```bash
mkdir -p .data/j283
.venv/bin/python - <<'PY'
import json
with open("notes/results/retained-evidence.json") as source:
    fits = json.load(source)["fits"]
with open(".data/j283/midpoints.json", "x") as out:
    json.dump({k: v["calibration"]["midpoint_info"]["midpoint"] for k, v in fits.items()}, out)
PY
JAX_PLATFORMS=cpu taskset -c 6,7 .venv/bin/python -m experiments.bias_rollout --data-dir .data/j280/first --midpoints .data/j283/midpoints.json --output-dir .data/j283/first
```
