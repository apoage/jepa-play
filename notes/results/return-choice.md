# Round 149 · Ask the predictor to act

The [bookmark predictor](return-prediction.md) now drives one executed decision. **The policy returned for every supported single-save request, but also returned on 148 of 4,608 unsupported requests.** A second SAVE made performance much worse. Keep this as an inspectable challenger.

The environment supplies an action history. A frozen predictor forecasts what RETURN would reveal. Its frozen target encoder embeds one requested observation. A learned linear head reads their normalized elementwise product and chooses RETURN for a positive logit, ABSTAIN otherwise. The simulator executes that command. It supplies neither the right answer nor other queries to the model. The action menu, matching representation, history, and decision time are engineered. A goal-conditioned choice has moved into learned weights. Choosing when to save, investigate or stop remains open.

## Executed decisions

Each cell gives strict groups out of 64 at delays 1, 2 and 3. Every query must succeed in both orders and both possible save positions. The overwrite challenge has just one valid position, the latest save. Counts in the final columns sum across three fits and three delays. Repeated worlds are paired measurements.

| History and policy | Fit 11 | Fit 12 | Fit 13 | Unsupported returns | Of which novel lures | Missed returns |
|---|---|---|---|---:|---:|---:|
| One SAVE, JEPA | 57/56/56 | 60/60/60 | 56/55/55 | 148 | 69 | 0 |
| One SAVE, fixed cosine | 48/48/49 | 49/48/48 | 47/48/48 | 388 | 152 | 0 |
| One SAVE, raw supervised predictor | 11/11/8 | 27/26/21 | 15/17/14 | 775 | 258 | 483 |
| Two SAVEs, JEPA | 44/45/47 | 33/33/33 | 3/2/4 | 390 | 33 | 198 |
| Two SAVEs, fixed cosine | 36/35/35 | 19/19/21 | 3/6/5 | 662 | 91 | 88 |

The registered gate requires at least 58 groups, a lead of at least 20 over each action-erased and shuffled control, and zero unsupported returns **in every cell**. Neither condition passes. Those shams won zero single-save groups and at most one overwrite group per cell. Always abstaining fails every group. An explicit register that copies the most recent SAVE and compares for equality succeeds in every group. The predictor's directional accuracy alone is insufficient for safe equality decisions.

## Reproduce

Freeze the twelve round 148 cores. Each JEPA policy uses 16,222 online values, 4,256 frozen target values for query encoding and 33 new coefficients, totaling 20,511 stored FP32 values. Fit only the last 33 with zero initialization, Adam 0.03, batch 128, 512 steps and sigmoid cross entropy on both preview queries. Use worlds 758000–758127 at delays 1 and 2, fit seeds 11–13, development world 11 and held worlds 758500–758563. Neither lures nor overwrites occur during fitting. Fixed cosine uses 0.5. No teacher or external knowledge store runs during inference.

Run the first two commands under the GPU lease with fresh output directories. The [demo](../../demos/bookmark.py) emits text and renders the 32 product coordinates asynchronously. Query 0 asks for the first preview, 1 the second and 2 an unrelated vector.

```bash
.venv/bin/python -m experiments.return_choice "$FITS" "$HEADS"
.venv/bin/python -m experiments.return_choice "$FITS" "$RESULTS" --evaluate "$HEADS"
JAX_PLATFORMS=cpu .venv/bin/python -m demos.bookmark "$FITS/jepa-11.npz" "$HEADS/jepa-11.npz" bookmark.html --overwrite --query 0
```
