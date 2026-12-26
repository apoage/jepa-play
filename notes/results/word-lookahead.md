# J193: Recurrent Lookahead vs Controls from Word Observations

**Overall gate:** PASS

## Scope & Disclosures
- Fresh seeds `[211, 212, 213]` with exact J192 protocol (`state=64`, `16832` trainable params in predictor + `v`, Adam `0.001`, `2000` updates, batch `32`).
- Word interface: `512 x 64 = 32768` additive embedding params fit in float64 via ridge (`lambda=0.001`) on `5120` paired training frames. Frozen across all arms.
- Direct RBF classifier control: float64 kernel `exp(-sq_dist / median_offdiag_sq_dist)`, `(K + 0.001 I) alpha = Y` on `1024` paired `(enc_start, enc_goal)` vectors (`128` dims) with one-hot 16-plan labels. Model size: `1024*128 + 1024*16 = 147456` stored floats. Extra supervision disclosed; no compute parity claim.
- All non-oracle arms receive word-encoded starts and goals only. Supplied exhaustive search over 16 action strings. No natural language, autonomous planning, or general reasoning claim.

## Per-Seed Results (All Queries)

| Seed | Method | Success | Hidden Top-1 | Ties |
|---:|:---|---:|---:|---:|
| 211 | four_step | 508/512 (99.22%) | 492/512 (96.09%) | 0 |
| 211 | single_depth | 46/512 (8.98%) | 37/512 (7.23%) | 427 |
| 211 | greedy | 106/512 (20.70%) | 94/512 (18.36%) | 0 |
| 211 | direct_rbf | 255/512 (49.80%) | 227/512 (44.34%) | 0 |
| 211 | oracle | 512/512 (100.00%) | 512/512 (100.00%) | 0 |
| 212 | four_step | 503/512 (98.24%) | 487/512 (95.12%) | 0 |
| 212 | single_depth | 52/512 (10.16%) | 48/512 (9.38%) | 427 |
| 212 | greedy | 122/512 (23.83%) | 108/512 (21.09%) | 0 |
| 212 | direct_rbf | 261/512 (50.98%) | 242/512 (47.27%) | 0 |
| 212 | oracle | 512/512 (100.00%) | 512/512 (100.00%) | 0 |
| 213 | four_step | 487/512 (95.12%) | 463/512 (90.43%) | 0 |
| 213 | single_depth | 41/512 (8.01%) | 36/512 (7.03%) | 437 |
| 213 | greedy | 115/512 (22.46%) | 99/512 (19.34%) | 0 |
| 213 | direct_rbf | 248/512 (48.44%) | 229/512 (44.73%) | 0 |
| 213 | oracle | 512/512 (100.00%) | 512/512 (100.00%) | 0 |

## Per-Seed Results (Novel Subset: Both State Pairs Unseen)

| Seed | Method | Success | Hidden Top-1 | Ties |
|---:|:---|---:|---:|---:|
| 211 | four_step | 433/437 (99.08%) | 421/437 (96.34%) | 0 |
| 211 | single_depth | 40/437 (9.15%) | 34/437 (7.78%) | 363 |
| 211 | greedy | 93/437 (21.28%) | 83/437 (18.99%) | 0 |
| 211 | direct_rbf | 216/437 (49.43%) | 195/437 (44.62%) | 0 |
| 211 | oracle | 437/437 (100.00%) | 437/437 (100.00%) | 0 |
| 212 | four_step | 424/432 (98.15%) | 409/432 (94.68%) | 0 |
| 212 | single_depth | 45/432 (10.42%) | 41/432 (9.49%) | 361 |
| 212 | greedy | 98/432 (22.69%) | 85/432 (19.68%) | 0 |
| 212 | direct_rbf | 209/432 (48.38%) | 193/432 (44.68%) | 0 |
| 212 | oracle | 432/432 (100.00%) | 432/432 (100.00%) | 0 |
| 213 | four_step | 425/445 (95.51%) | 402/445 (90.34%) | 0 |
| 213 | single_depth | 36/445 (8.09%) | 31/445 (6.97%) | 377 |
| 213 | greedy | 98/445 (22.02%) | 82/445 (18.43%) | 0 |
| 213 | direct_rbf | 208/445 (46.74%) | 191/445 (42.92%) | 0 |
| 213 | oracle | 445/445 (100.00%) | 445/445 (100.00%) | 0 |

## Pooled Results

| Subset | Method | Success | Hidden Top-1 | Ties |
|:---|:---|---:|---:|---:|
| all | four_step | 1498/1536 (97.53%) | 1442/1536 (93.88%) | 0 |
| all | single_depth | 139/1536 (9.05%) | 121/1536 (7.88%) | 1291 |
| all | greedy | 343/1536 (22.33%) | 301/1536 (19.60%) | 0 |
| all | direct_rbf | 764/1536 (49.74%) | 698/1536 (45.44%) | 0 |
| all | oracle | 1536/1536 (100.00%) | 1536/1536 (100.00%) | 0 |
| novel | four_step | 1282/1314 (97.56%) | 1232/1314 (93.76%) | 0 |
| novel | single_depth | 121/1314 (9.21%) | 106/1314 (8.07%) | 1101 |
| novel | greedy | 289/1314 (21.99%) | 250/1314 (19.03%) | 0 |
| novel | direct_rbf | 633/1314 (48.17%) | 579/1314 (44.06%) | 0 |
| novel | oracle | 1314/1314 (100.00%) | 1314/1314 (100.00%) | 0 |

## Paired Wins / Losses (Pooled)

| Subset | Comparison | Wins | Losses |
|:---|:---|---:|---:|
| all | four_step_vs_single_depth | 1364 | 5 |
| all | four_step_vs_greedy | 1162 | 7 |
| all | four_step_vs_direct_rbf | 747 | 13 |
| novel | four_step_vs_single_depth | 1166 | 5 |
| novel | four_step_vs_greedy | 999 | 6 |
| novel | four_step_vs_direct_rbf | 661 | 12 |

## Gate Summary
- Distinct fits across seeds: `True`
- Seed 211: PASS (split_ok=True, all_words_covered=True, frozen_ok=True, oracle_perfect=True, novel_count_ge_350=True, four_step_all_ge_90=True, four_step_novel_ge_90=True, all_beats_single_depth_5pp=True, novel_beats_single_depth_5pp=True, all_beats_greedy_5pp=True, novel_beats_greedy_5pp=True, all_beats_direct_rbf_5pp=True, novel_beats_direct_rbf_5pp=True)
- Seed 212: PASS (split_ok=True, all_words_covered=True, frozen_ok=True, oracle_perfect=True, novel_count_ge_350=True, four_step_all_ge_90=True, four_step_novel_ge_90=True, all_beats_single_depth_5pp=True, novel_beats_single_depth_5pp=True, all_beats_greedy_5pp=True, novel_beats_greedy_5pp=True, all_beats_direct_rbf_5pp=True, novel_beats_direct_rbf_5pp=True)
- Seed 213: PASS (split_ok=True, all_words_covered=True, frozen_ok=True, oracle_perfect=True, novel_count_ge_350=True, four_step_all_ge_90=True, four_step_novel_ge_90=True, all_beats_single_depth_5pp=True, novel_beats_single_depth_5pp=True, all_beats_greedy_5pp=True, novel_beats_greedy_5pp=True, all_beats_direct_rbf_5pp=True, novel_beats_direct_rbf_5pp=True)

## Replication and limits

The [second GPU run](word-lookahead-repeat.json) passed separately on the same
1,536 queries. Both summaries and all choices matched. Only single-depth
squared distances differed on three rows for seed 211 and two for seed 212.
The largest absolute change was 0.0010003. The minimizing sets stayed identical.
The source of the numerical difference is unresolved.

The single-depth control adds action effects at a fixed state. It cannot
distinguish permutations with the same action counts and had ties on 1,291
queries. The greedy policy updates its state but looks ahead just one action
at each decision. The direct classifier uses plan labels and the planner
learns from intermediate state targets. This comparison does not isolate
recurrent depth from search cost, training targets or model choice.
