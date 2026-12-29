# Round 157 · A frozen controller with a removable store

The same 12,737 active FP32 parameters from [round 156](missing-inspection.md)
controlled inspection and refusal with real VectorMemory reads. No training or
teacher inference was needed. Three independent policy fits (11–13) each passed
64/64 joint groups at gaps 1, 2 and 4. A public threshold script tied this result.
Resetting recurrent state every tick scored 0/64 throughout.

Each row below describes one fit over 64 worlds × 3 gaps × 3 starting offsets ×
4 sign combinations. All three fits matched exactly.

| Store | Correct / 2,304 | Model decision | Lookups | Rows scanned |
| --- | ---: | --- | ---: | ---: |
| Complete | 2,304 | answer | 4,608 | 46,080 |
| First key absent | 2,304 | refuse | 2,304 | 20,736 |
| Second key absent | 2,304 | refuse | 4,608 | 41,472 |
| Disconnected | 2,304 | refuse | 0 | 0 |
| Two sources disagree | 2,304 | refuse | 9,216 | 92,160 |
| Second sign silently reversed | 0 | wrong answer | 4,608 | 46,080 |

**The controller still trusts a single plausible false reply.** The harness
compares two sources and maps disagreement or absence to zero. The model
receives no mode flag. It chooses advance, inspect, same, different or refuse.
The harness supplies the cue × key product, cursor, lookup key, exact matching,
budget and text labels. Retrieval uses a separate store per episode with up to
ten 32-dimensional keys and values per source. Offline refusal is useful here
because the signs are unpredictable. It does not show general offline reasoning.

The gate fixed before scoring required at least 58/64 worlds correct across
all 12 variants and all five supported modes at each gap and fit, a lead of
20 groups over reset, no premature answers or false refusals, and zero offline
calls. Silent inversion was a separate stress test. A second reconstruction
from cue positions and labels reproduced every action across 41,472 policy
episodes including inversion. This is a controlled integration result. The
teacher-defined task and action vocabulary remain unchanged.

## Run locally

Use the round 156 training recipe to create the policy files. Set FITS to
that directory. Evaluation writes to a new directory. Omit --out for an
interactive terminal trace of the first row of the development example.

```bash
export JAX_PLATFORMS=cpu
.venv/bin/python -m experiments.live_inspect_replay "$FITS" --mode conflict
.venv/bin/python -m experiments.live_inspect_replay "$FITS" --mode swap
.venv/bin/python -m experiments.live_inspect_replay "$FITS" --out .data/live-inspect-primary
```

DEV used world 11. Primary worlds were 792500–792563. A renderer blocked until
the final text returned all 108 ordered tiles over 18 development traces
(three fits × six modes). Each tile uses the detached 38-dimensional state at
the decision. Terminal display collects tiles after the last text. A second
device check on the earlier round 156 benchmark matched all arrays across
51 input and trajectory bundles on CPU and CMP 170HX.
