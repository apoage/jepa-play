# J229: Text Transitions (Learned One-Hop Update Composed Four Times)

**Overall gate:** PASS

## Config

- Seeds: `[244, 245, 246]` (fitted count: `3`)
- Entities: `24` (2 sets of 12), cycle length `12`
- Train: `4096` within-set cycles/seed; Test: `512` alternating-set cycles/seed
- Model: shared MLP `Dense(192,256)` -> `gelu` -> `Dense(256,128)` split K/V (64D each), softmax temperature `10.0`
- Training: Adam `0.001`, `3000` steps, batch `64`, one-hop `1 - cosine` loss only
- Disclosure: symbolic cycle traversal ceiling is 1.000 by construction and is never used in learned inference. Known template, fixed 4-step budget, supplied start entity and clause boundaries. No claim of beating a parser, compute parity, autonomous depth, or natural language.

## Per-Seed Results

| Seed | Init Loss | Final Loss | Fwd k1 | Fwd k4 | Rev k4 | Both | Single-Upd Ctrl | Flip-Verbs Ctrl | Sym Ceil | Gate |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| 244 | 0.9980 | 0.0004 | 1.000 | 0.998 | 0.998 | 0.996 | 0.000 | 0.000 | 1.000/1.000 | PASS |
| 245 | 1.0030 | 0.0004 | 1.000 | 0.998 | 1.000 | 0.998 | 0.000 | 0.000 | 1.000/1.000 | PASS |
| 246 | 1.0202 | 0.0004 | 1.000 | 0.996 | 0.998 | 0.994 | 0.000 | 0.000 | 1.000/1.000 | PASS |

## Fingerprints & Checks

| Seed | fp_init | fp_trained | fp_after_eval | freeze_ok | split_ok | elapsed_s |
|---:|:---|:---|:---|:---|:---|---:|
| 244 | `af9f6f5f7496b3a6` | `16790d8949fb8849` | `16790d8949fb8849` | `True` | `True` | 59.957 |
| 245 | `37ac5a532262ac15` | `47ca2a735396d987` | `47ca2a735396d987` | `True` | `True` | 8.642 |
| 246 | `efffe9a37f4e1e16` | `ca6c31fa3e79fbe0` | `ca6c31fa3e79fbe0` | `True` | `True` | 9.148 |

## Replication and interpretation

In each run the learned update reached 1,532 of 1,536 forward targets and
1,534 reversed targets at step four. It solved both directions on 1,530
cycles. The [independent repeat](text-transitions-repeat.json) used the same
examples. Fitted fingerprints and cosine scores differed, as did some
predictions on seed 246. The archives retain the winning cosine per step
rounded to six decimals. Replay checks the saved decisions against the
clauses. The other 23 scores per step are unavailable for a fresh argmax.

This is a separate 82,304-parameter transition model with 1,664 fixed
embedding entries. A clause has exactly three tokens, such as “A follows B”
or “B precedes A”. Both direct the update from A to B. The network receives
shuffled clauses and a starting token. Training covers individual steps.
Each predicted vector becomes the next query without decoding an entity.

The original target differs from both the first hop and the reversed fourth
hop on every 12-cycle. The two near-zero controls test direction and depth.
They do not measure a direct model trained to answer four-hop questions.
A symbolic traversal solves every example. Transfer to new names, wording,
missing links and variable depth remains open.
