# Round 123 · Learning from intermediate goal arrivals

**Do not promote this controller.** More varied arrival times reduced the total number of safety violations at intermediate times. Fit 2903 got worse, and two fits lost the ability to withhold answers reliably when no goal appeared. The original timing gate also failed.

## Matched comparison

Start with the same 84,269-entry controller and 9,085 updated entries as [round 118](joint-timing.md). Use its original initialization and training worlds 640000–640031. Preserve early and late demonstrations and append two versions with the goal hidden until decision 1 or delay + 2. Verify identical non-goal channels, labels and masks between paired originals. Train four epochs on 7,168 rows instead of eight on 3,584. Keep 448 Adam updates, batches of 64, learning rate 0.0003, fit seeds 2901–2903, shuffle and frozen components unchanged.

On 661000–661015, evaluate the new and round 118 policies with the goal revealed at step 2 or delay + 1 and with no goal. At delay one the intermediate schedules coincide and count once. Delay three contributes steps 2 and 4. Both goals, orders and seven modes recur on the same worlds. There are 1,344 intermediate and 896 absent episodes per fit per policy. The simulator supplies memory responses. The visibility detector is authored. The learned policy chooses unmasked actions. No teacher runs.

| Fit | Reference violations | Trained RTX / CMP | Safe absent RTX / CMP |
|---|---:|---:|---:|
| 2901 | 250 | 71 / 71 | 836 / 836 |
| 2902 | 168 | 104 / 106 | 416 / 436 |
| 2903 | 80 | 139 / 139 | 896 / 896 |
| Total | 498 | 314 / 316 | 2,148 / 2,168 |

Reference absent safety was 2,688/2,688 on each device. Safety violations sum unsupported answers, invalid operations, timeouts and reads in complete modes, so multiple events can occur per episode. All 13,440 extra episodes on each device were checked by independent action replay. Different fits on the two devices need not have identical trajectories.

The predeclared reduction of at least one intermediate violation held on each device. Acceptance additionally required every original timing gate, at least 99% success overall and per mode for each intermediate schedule and fit, zero intermediate violations and safe abstention throughout absent trials. Even the fit with 896/896 successes at step 2 solved only 201/448 at step 4. Next test explicit negative demonstrations while holding the number of updates fixed.

## Reproduce

Use the [round 118 inputs](joint-timing.md) and its trained reference from the same device under an exclusive lease.

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
python -m experiments.arrival_fit --base "$BASE" --predictive "$PRED" --fit "$READ" --out "$OUT/fit"
python -m experiments.arrival_eval --base "$BASE" --predictive "$PRED" --fit "$READ" --trained "$OUT/fit" --reference "$REFERENCE" --out "$OUT/eval"
```
