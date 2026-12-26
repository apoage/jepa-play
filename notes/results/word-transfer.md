# J192: Learned Word Embeddings Driving a Frozen Planning Core

**Overall gate:** PASS

## Scope & Disclosures
- Fresh seeds `[208, 209, 210]` with the exact J190 clean planner protocol (`state=64`, `16832` trainable params in predictor + `v`, Adam `0.001`, `2000` updates, batch `32`).
- Word interface (separate parameter count): `512 x 64 = 32768` additive embedding parameters fit in float64 via ridge `(X.T X + 0.001 I) W = X.T Z` on `5120` paired training frames.
- `X` is two-hot by exact token identity only (no numeric parsing, lexicon centers, `Q`, dynamics, test data, hidden labels, or goals in the fitter). `W` is frozen after fitting.
- **Paired supervision:** uses paired clean training frames to supervise the word embedding.
- **Order invariance by construction:** additive sum of two learned rows is commutative, so reversed word pairs yield identical encodings.
- **Supplied exhaustive search:** planning still enumerates all 16 supplied four-action strings. No natural language or autonomous search claim.

## Per-Seed Embedding Diagnostics

| Seed | Vocab Seen | Missing Test | Design Rank | Embed Rank | Novel Count | Recon RMS L2 | Recon Max L2 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 208 | 512/512 | 0 | 511 | 64 | 445/512 | 0.0106 | 0.0205 |
| 209 | 512/512 | 0 | 511 | 64 | 447/512 | 0.0106 | 0.0219 |
| 210 | 512/512 | 0 | 511 | 64 | 435/512 | 0.0108 | 0.0208 |

## Per-Seed Planning Results (All Queries)

| Seed | Method | Success | Agree w/ Clean | Hidden Top-1 | Ties |
|---:|:---|---:|---:|---:|---:|
| 208 | clean | 485/512 (94.73%) | 512/512 (100.00%) | 462/512 (90.23%) | 0 |
| 208 | words | 482/512 (94.14%) | 500/512 (97.66%) | 459/512 (89.65%) | 0 |
| 208 | words_reversed | 482/512 (94.14%) | 500/512 (97.66%) | 459/512 (89.65%) | 0 |
| 208 | words_rolled | 39/512 (7.62%) | 40/512 (7.81%) | 39/512 (7.62%) | 0 |
| 208 | oracle | 512/512 (100.00%) | 462/512 (90.23%) | 512/512 (100.00%) | 0 |
| 209 | clean | 511/512 (99.80%) | 512/512 (100.00%) | 497/512 (97.07%) | 0 |
| 209 | words | 507/512 (99.02%) | 503/512 (98.24%) | 492/512 (96.09%) | 0 |
| 209 | words_reversed | 507/512 (99.02%) | 503/512 (98.24%) | 492/512 (96.09%) | 0 |
| 209 | words_rolled | 31/512 (6.05%) | 30/512 (5.86%) | 30/512 (5.86%) | 0 |
| 209 | oracle | 512/512 (100.00%) | 497/512 (97.07%) | 512/512 (100.00%) | 0 |
| 210 | clean | 507/512 (99.02%) | 512/512 (100.00%) | 496/512 (96.88%) | 0 |
| 210 | words | 504/512 (98.44%) | 503/512 (98.24%) | 494/512 (96.48%) | 0 |
| 210 | words_reversed | 504/512 (98.44%) | 503/512 (98.24%) | 494/512 (96.48%) | 0 |
| 210 | words_rolled | 23/512 (4.49%) | 24/512 (4.69%) | 23/512 (4.49%) | 0 |
| 210 | oracle | 512/512 (100.00%) | 496/512 (96.88%) | 512/512 (100.00%) | 0 |

## Per-Seed Planning Results (Novel Subset: Both State Pairs Unseen)

| Seed | Method | Success | Agree w/ Clean | Hidden Top-1 | Ties |
|---:|:---|---:|---:|---:|---:|
| 208 | clean | 421/445 (94.61%) | 445/445 (100.00%) | 400/445 (89.89%) | 0 |
| 208 | words | 418/445 (93.93%) | 434/445 (97.53%) | 398/445 (89.44%) | 0 |
| 208 | words_reversed | 418/445 (93.93%) | 434/445 (97.53%) | 398/445 (89.44%) | 0 |
| 208 | words_rolled | 36/445 (8.09%) | 37/445 (8.31%) | 36/445 (8.09%) | 0 |
| 208 | oracle | 445/445 (100.00%) | 400/445 (89.89%) | 445/445 (100.00%) | 0 |
| 209 | clean | 446/447 (99.78%) | 447/447 (100.00%) | 433/447 (96.87%) | 0 |
| 209 | words | 442/447 (98.88%) | 438/447 (97.99%) | 428/447 (95.75%) | 0 |
| 209 | words_reversed | 442/447 (98.88%) | 438/447 (97.99%) | 428/447 (95.75%) | 0 |
| 209 | words_rolled | 26/447 (5.82%) | 25/447 (5.59%) | 25/447 (5.59%) | 0 |
| 209 | oracle | 447/447 (100.00%) | 433/447 (96.87%) | 447/447 (100.00%) | 0 |
| 210 | clean | 432/435 (99.31%) | 435/435 (100.00%) | 421/435 (96.78%) | 0 |
| 210 | words | 428/435 (98.39%) | 427/435 (98.16%) | 418/435 (96.09%) | 0 |
| 210 | words_reversed | 428/435 (98.39%) | 427/435 (98.16%) | 418/435 (96.09%) | 0 |
| 210 | words_rolled | 20/435 (4.60%) | 21/435 (4.83%) | 20/435 (4.60%) | 0 |
| 210 | oracle | 435/435 (100.00%) | 421/435 (96.78%) | 435/435 (100.00%) | 0 |

## Pooled Results

| Subset | Method | Success | Agree w/ Clean | Hidden Top-1 | Ties |
|:---|:---|---:|---:|---:|---:|
| all | clean | 1503/1536 (97.85%) | 1536/1536 (100.00%) | 1455/1536 (94.73%) | 0 |
| all | words | 1493/1536 (97.20%) | 1506/1536 (98.05%) | 1445/1536 (94.08%) | 0 |
| all | words_reversed | 1493/1536 (97.20%) | 1506/1536 (98.05%) | 1445/1536 (94.08%) | 0 |
| all | words_rolled | 93/1536 (6.05%) | 94/1536 (6.12%) | 92/1536 (5.99%) | 0 |
| all | oracle | 1536/1536 (100.00%) | 1455/1536 (94.73%) | 1536/1536 (100.00%) | 0 |
| novel | clean | 1299/1327 (97.89%) | 1327/1327 (100.00%) | 1254/1327 (94.50%) | 0 |
| novel | words | 1288/1327 (97.06%) | 1299/1327 (97.89%) | 1244/1327 (93.75%) | 0 |
| novel | words_reversed | 1288/1327 (97.06%) | 1299/1327 (97.89%) | 1244/1327 (93.75%) | 0 |
| novel | words_rolled | 82/1327 (6.18%) | 83/1327 (6.25%) | 81/1327 (6.10%) | 0 |
| novel | oracle | 1327/1327 (100.00%) | 1254/1327 (94.50%) | 1327/1327 (100.00%) | 0 |

## Paired Wins / Losses (Pooled)

| Subset | Comparison | Wins | Losses |
|:---|:---|---:|---:|
| all | words_vs_clean | 3 | 13 |
| all | words_vs_rolled | 1402 | 2 |
| novel | words_vs_clean | 2 | 13 |
| novel | words_vs_rolled | 1208 | 2 |

## Gate Summary
- Distinct fits across seeds: `True`
- Seed 208: PASS (split=True, covered=True, frozen=True, oracle=True, rev_identical=True, clean>=90=True, words>=90=True, retains>=95%=True, beat_rolled>=30pp=True, novel>=350=True, novel_words>=90=True)
- Seed 209: PASS (split=True, covered=True, frozen=True, oracle=True, rev_identical=True, clean>=90=True, words>=90=True, retains>=95%=True, beat_rolled>=30pp=True, novel>=350=True, novel_words>=90=True)
- Seed 210: PASS (split=True, covered=True, frozen=True, oracle=True, rev_identical=True, clean>=90=True, words>=90=True, retains>=95%=True, beat_rolled>=30pp=True, novel>=350=True, novel_words>=90=True)

## Replication and interpretation

A [second GPU run](word-transfer-repeat.json) with the same seeds reproduced
the complete score file byte for byte. Both passed separately. The runs cover
1,536 distinct decisions, including 1,327 with both word combinations unseen.
Every individual word appeared in training. Each word names a specific axis
and bin, so the task does not require resolving roles from sentence structure.
The reported numerical embedding rank uses the default float64 tolerance on
a fit to float32 targets. The underlying clean signal has four coordinates.
