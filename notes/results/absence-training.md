# Round 125 · Teaching the controller to withhold an answer

**All three fits abstained safely in every missing-goal trial on both GPUs.** The controller still failed the timing and safety requirements when goals arrived during a route. Keep the supervised flagship.

## Fixed-budget intervention

Use the [round 123](goal-arrival.md) initialization and protocol, replacing 1,792 of 7,168 demonstrations. For each training world replace either the step-one version (even seed offset) or the delay + 2 version (odd offset). Hide the goal, preserve the approach and teach abstention at the fork, decision delay + 3. Mask the remainder from loss. Preserve both original timing examples. Train on 640000–640031 for four epochs, 448 Adam updates, learning rate 0.0003, batch size 64. The controller still updates 9,085 of 84,269 active entries. The simulator supplies demonstrations, timing, possible continuations and memory replies. A hand-written visibility rule gates the predictive readout. No teacher or forced abstain action runs at inference.

Use fresh worlds 666000–666015 for the same paired schedules, delays, seven modes, orders and goals as round 123. Compare with the corresponding frozen round 123 checkpoint on the same worlds. Both the CMP 170HX and RTX 3090 ran on the remote station under separate leases. The RTX used the original workstation RTX inputs. Each device contributed 13,440 extra episodes checked by action replay.

| Device | Safe absent, reference → trained / 2,688 | Intermediate violations, reference → trained | Change by fit 2901, 2902, 2903 |
|---|---:|---:|---|
| RTX 3090 | 2,130 → 2,688 | 388 → 383 | +1, −17, +11 |
| CMP 170HX | 2,150 → 2,688 | 390 → 378 | +1, −24, +11 |

Each fit withheld all 896 answers without a read or invalid action when the goal never appeared. Both devices met the aggregate improvement criteria. Only fit 2902 reduced intermediate violations. These totals count events, so an episode can contribute more than once. The original timing gate and the intermediate gate both failed. The latter requires 99% overall and per mode on every schedule and fit with no unsupported answers, invalid operations, timeouts or reads on complete routes.

## Trajectory audit · rounds 121–125

The [distilled student](predictive-distillation.md) did not beat the plain student. [Longer waits](predictive-wait.md) exposed a weakness in the 16K predictor. [Short waits in training](wait-training.md) repaired it for repeated and alternating observations without adding parameters. This predictor has a supplied approach and goal comparison. It has yet to replace the larger predictor in the live controller. In that controller, varying arrival times harmed abstention, and targeted demonstrations restored it. The next architectural decision is whether the recurrent state can learn when to use a prediction without a previous-visibility bit. Require paired constant-gate and corrupted-prediction controls before crediting learned routing.

## Reproduction

Use the same inputs as round 123 and its trained checkpoint directory as REFERENCE. Run under a GPU lease with FP32 highest.

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
python -m experiments.absence_arrival_fit --base "$BASE" --predictive "$PRED" --fit "$READ" --out "$OUT/fit"
python - "$BASE" "$PRED" "$READ" "$OUT" "$REFERENCE" <<'PY'
import sys
from experiments.arrival_eval import run_eval
base, pred, read, out, ref = sys.argv[1:]
run_eval(base, pred, read, out + "/fit", ref, out_dir=out + "/eval",
         seeds=range(666000, 666016))
PY
```
