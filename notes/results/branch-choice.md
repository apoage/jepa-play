# J179 · Choosing a launch from a 16-step prediction

**Both runs missed the primary gate.** With correction at every step the predictor chose the right launch for 1,272 of 1,536 goals (82.81%). On seed 182 it got 403/512, seven short of the required 410. The other seeds got 454 and 415. Both simple baselines trailed by more than the required 15 percentage points on every seed.

Correcting only the terminal state gave 371/1,536 (24.15%). The observed 58.66 percentage point gap is descriptive. The predeclared rule for an advantage over terminal correction required both runs to pass the primary gate as well.

The [worker run](branch-choice.json) and [lead retraining](branch-choice-repeat.json) produced byte-identical result files including fit fingerprints. The tables apply to each run separately. There are 384 independent starting points across the three worlds. Four queries share each start and the repeat reuses the same data. Feedback got all four choices right on 213 starts.

The simulator supplied the state immediately after each launch. This tests choosing among supplied alternatives by predicting their consequences. Learning the effect of an action from its label and planning sequences remain open. Distances were rounded to eight decimals before selection. No minimum ties occurred.

## Protocol & Scope
- Fresh seeds `181, 182, 183`; J171 trainer unchanged (`16704` trainable predictor params, `4096` one-step pairs, batch `128`, Adam `0.001`, `2000` steps). J171 test ignored.
- New `default_rng(seed*1000+8)`: `128` independent uniform angle starts, four alternative launches `(+0.25,0), (-0.25,0), (0,+0.25), (0,-0.25)` radians, independently shuffled candidate order per start.
- `16` J171 steps simulated from each launch, rendered with that world's `Q`. All 4 exact terminal states queried as goals in independently shuffled order (`512` queries, `128` grouped starts per seed).
- All branches predicted once before seeing goals; no `Q`, angles, branch IDs, labels, position, or goals in predictor. Scorer receives only 4 candidate vectors and 1 goal, min squared distance, exact ties wrong.
- Primary arm `feedback`: J178 training-only SVD `99.99%` feedback using J177 native float64 protocol. Dense native QR identity control `<= 1e-4` max abs vs `free` across all 16 steps.
- No learned action encoder, multi-action planning, teacher, retrieval, or general reasoning claim.
- Config: seeds `[181, 182, 183]`, state `64`, horizon `16`, starts `128`, branches `4`, launch delta `0.25`.

## Per-Seed Results

| Seed | Rank | Energy | Dense QR delta | Arm | Exact | Acc | Ties | All-4 Starts |
|---:|---:|---:|---:|:---|---:|---:|---:|---:|
| 181 | 4 | 1.000000 | 0.00e+00 | feedback | 454/512 | 88.67% | 0 | 82/128 |
| 181 | 4 | 1.000000 | 0.00e+00 | score_only | 126/512 | 24.61% | 0 | 0/128 |
| 181 | 4 | 1.000000 | 0.00e+00 | free | 126/512 | 24.61% | 0 | 0/128 |
| 181 | 4 | 1.000000 | 0.00e+00 | affine_ridge | 156/512 | 30.47% | 0 | 0/128 |
| 181 | 4 | 1.000000 | 0.00e+00 | nearest_launch | 116/512 | 22.66% | 0 | 0/128 |
| 181 | 4 | 1.000000 | 0.00e+00 | oracle | 512/512 | 100.00% | 0 | 128/128 |
| 182 | 4 | 1.000000 | 0.00e+00 | feedback | 403/512 | 78.71% | 0 | 60/128 |
| 182 | 4 | 1.000000 | 0.00e+00 | score_only | 124/512 | 24.22% | 0 | 0/128 |
| 182 | 4 | 1.000000 | 0.00e+00 | free | 129/512 | 25.20% | 0 | 0/128 |
| 182 | 4 | 1.000000 | 0.00e+00 | affine_ridge | 167/512 | 32.62% | 0 | 0/128 |
| 182 | 4 | 1.000000 | 0.00e+00 | nearest_launch | 119/512 | 23.24% | 0 | 0/128 |
| 182 | 4 | 1.000000 | 0.00e+00 | oracle | 512/512 | 100.00% | 0 | 128/128 |
| 183 | 4 | 1.000000 | 0.00e+00 | feedback | 415/512 | 81.05% | 0 | 71/128 |
| 183 | 4 | 1.000000 | 0.00e+00 | score_only | 121/512 | 23.63% | 0 | 0/128 |
| 183 | 4 | 1.000000 | 0.00e+00 | free | 127/512 | 24.80% | 0 | 0/128 |
| 183 | 4 | 1.000000 | 0.00e+00 | affine_ridge | 160/512 | 31.25% | 0 | 0/128 |
| 183 | 4 | 1.000000 | 0.00e+00 | nearest_launch | 117/512 | 22.85% | 0 | 0/128 |
| 183 | 4 | 1.000000 | 0.00e+00 | oracle | 512/512 | 100.00% | 0 | 128/128 |

Always-first chance (pooled): 384/1536 (25.00%)

## Pooled Results (3 seeds, 1536 queries, 384 starts)

| Arm | Exact | Acc | Ties | All-4 Starts |
|:---|---:|---:|---:|---:|
| feedback | 1272/1536 | 82.81% | 0 | 213/384 |
| score_only | 371/1536 | 24.15% | 0 | 0/384 |
| free | 382/1536 | 24.87% | 0 | 0/384 |
| affine_ridge | 483/1536 | 31.45% | 0 | 0/384 |
| nearest_launch | 352/1536 | 22.92% | 0 | 0/384 |
| oracle | 1536/1536 | 100.00% | 0 | 384/384 |

## Paired Wins / Losses (Pooled)

| Comparison | Wins | Losses |
|:---|---:|---:|
| feedback_vs_affine_ridge | 845 | 56 |
| feedback_vs_nearest_launch | 971 | 51 |
| feedback_vs_free | 957 | 67 |
| feedback_vs_score_only | 954 | 53 |
| score_only_vs_free | 229 | 240 |

## Gate Summary
- Distinct fits across seeds: `True`
- All seeds passed: `False`
- Feedback vs score_only pooled gain: `+58.66pp` (>= +2pp this run: `True`; requires both runs passing to claim)

- Seed 181: PASS (rank=4, leak=True, id=True, oracle=True, fb>=80%=True, +15pp_affine=True, +15pp_nearest=True)
- Seed 182: FAIL (rank=4, leak=True, id=True, oracle=True, fb>=80%=False, +15pp_affine=True, +15pp_nearest=True)
- Seed 183: PASS (rank=4, leak=True, id=True, oracle=True, fb>=80%=True, +15pp_affine=True, +15pp_nearest=True)
