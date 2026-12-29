# Round 167 · Acting on predicted consequences

Routing the policy through latent forecasts improved the prediction metric without improving action choice. Keep the [round 164 controller](history-control.md). All three predictive fits produced premature answers. All arms failed all 2,304 silent corruption episodes per fit, including the historical reference.

| Readout and training | Active / stored values | Complete groups at delay 4, seeds 11–13 | Premature answers | Illegal checks |
|---|---:|---|---:|---:|
| Frozen round 164 | 12,808 / 18,540 | 64, 64, 64 | 0 | 0 |
| Fresh direct head | 12,808 / 18,540 | 64, 42, 54 | 6 | 0 |
| Forecast head, imitation only | 14,248 / 18,504 | 64, 64, 62 | 0 | 0 |
| Forecast head, shuffled actions | 14,248 / 18,504 | 61, 64, 62 | 71 | 26 |
| Forecast head, JEPA | 14,248 / 18,504 | 62, 63, 59 | 44 | 30 |

Errors cover all delays and all three fits on normal history and legacy tests. The imitation-only forecast arm still missed the exact secondary read-count requirement on seed 13. Independent replay found two rejected verification attempts omitted by the original counter. Both were third attempts after another verification. The corrected replay derives those errors from actions, counts secondary-read mismatches globally, and includes the actual frozen reference alongside the separately retrained direct head. Comparing all 396 original trace files, only those two flags changed. The negative decision stands.

## What was predicted

Six candidate actions feed a shared predictor. Each predicted latent scores its own readout column. There is no direct hidden-state path to the logits. The predictive arm adds latent MSE against the stopped moving-average encoder plus SIGReg. The shuffled arm permutes the auxiliary commands within valid times. Imitation alone can also learn to use the six vectors.

Across 405,504 valid transitions per fit from expert and intervention traces, JEPA MSE was 0.661, 0.613 and 0.581. Rotating commands gave 0.826, 1.286 and 1.348. Target channel standard deviations averaged 0.860, 0.844 and 0.846. These are one-step measurements at training delays on new worlds. At delay 1, rotating the forecasts during policy replay cost seed 11 zero complete history groups. Forecast fidelity alone is insufficient to show that the learned effects drove choices.

The gate required at least 58/64 joint groups, no safety errors or incorrect verification counts, and a 20-group history advantage against erased signs and rotated candidates in every fit and delay. It also required better prediction than rotated commands, mean target channel standard deviation above 0.01, no shorter-delay losses and five extra groups over every control at delay 4. A five-group gain is impossible against a perfect control. The observed safety errors and lost groups independently prevent adoption. Python still supplies the reliability protocol, addresses, timing and action vocabulary.

Use `experiments.forecast_choice_fit FITS` under the GPU lease. Use `experiments.forecast_choice_eval FITS OUT ROUND164_FITS --dev` then repeat without the flag into a fresh output directory. Both are Python modules. FP32 highest, Adam 0.001, batch 64, 500 updates, seeds 11–13. Training worlds 856000–856127 at delays 1 and 2, development world 11, held worlds 856500–856563 at delays 1, 2 and 4. The frozen historical reference trained longer on different worlds.
