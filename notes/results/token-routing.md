# J232: Token Routing (Soft Copy Bias Over Three Surface Positions)

**Overall gate:** PASS

## Config

- Seeds: `[244, 245, 246]` (fitted count: `3`)
- Trainable parameters: `50950` (smaller than J231's `82304`)
- Encoder (only change vs J231): shared `Dense(192,256)` -> `gelu` -> `Dense(256,6)`, reshaped to `[2,3]`, softmax over all 3 surface positions independently for key and value; weighted sum of the 3 original 64D token vectors (soft copy bias).
- Entities: `24` (2 sets of 12), cycle length `12`, dim `64`, attention temp `10.0`
- Train: `4096` within-set cycles/seed; Test: `512` alternating-set cycles/seed
- Training: Adam `0.001`, `3000` steps, batch `64`, one-hop `1 - cosine` loss
- Disclosure: soft copy bias and smaller model explicitly noted. Fresh random vectors, fixed grammar, supplied segmentation/start/horizon. No claim of natural language or fresh worlds.

## Per-Seed Results

| Seed | Arm | Fwd k1 | Fwd k2 | Fwd k3 | Fwd k4 | Rev k1 | Rev k4 | Both | Single-Upd Ctrl | Flip-Verbs Ctrl | ΔFwd k4 vs J231 new | Gate |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| 244 | original | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | +0.877 | PASS |
| 244 | permuted | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | +0.877 | PASS |
| 244 | new | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | +0.877 | PASS |
| 244 | new_discrete | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | +0.877 | diag |
| 245 | original | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | +0.877 | PASS |
| 245 | permuted | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | +0.877 | PASS |
| 245 | new | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | +0.877 | PASS |
| 245 | new_discrete | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | +0.877 | diag |
| 246 | original | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | +0.807 | PASS |
| 246 | permuted | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | +0.807 | PASS |
| 246 | new | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | +0.807 | PASS |
| 246 | new_discrete | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | +0.807 | diag |

## Losses, Fingerprints & Hashes

| Seed | Init Loss | Final Loss | fp_init | fp_trained | fp_after_eval | freeze_ok | batch_sha256 | tables_sha256 | no_dup_rows | no_dup_vecs |
|---:|---:|---:|:---|:---|:---|:---|:---|:---|:---|:---|
| 244 | 0.6239 | 0.0000 | `60166bc585f6e367` | `bffe054d0d646919` | `bffe054d0d646919` | `True` | `317f7f1b657e23ec` | `3dcbc8bbc43ed609` | `True` | `True` |
| 245 | 0.7140 | 0.0000 | `4f2918572d8a7e0f` | `2492f259d56e75bd` | `2492f259d56e75bd` | `True` | `245f4ba7bd506bd5` | `00f5d4cbb6c62ca8` | `True` | `True` |
| 246 | 0.7037 | 0.0000 | `eeab9594c17af106` | `e226d8521945eaf2` | `e226d8521945eaf2` | `True` | `d3b13ab56f14dbb5` | `87474cc3e16fba08` | `True` | `True` |

## Step-1 Learned Position Weights by Verb (new arm, post-inference audit)

| Seed | Verb | Key [pos0, pos1, pos2] | Value [pos0, pos1, pos2] |
|---:|:---|:---|:---|
| 244 | follows | [0.760676, 0.146766, 0.092558] | [0.002067, 0.001883, 0.996051] |
| 244 | precedes | [0.082564, 0.147564, 0.769872] | [0.996381, 0.001765, 0.001853] |
| 245 | follows | [0.780215, 0.129258, 0.090527] | [0.001755, 0.0019, 0.996343] |
| 245 | precedes | [0.092033, 0.151473, 0.756495] | [0.996192, 0.001881, 0.001927] |
| 246 | follows | [0.740251, 0.170016, 0.089733] | [0.002193, 0.001775, 0.996031] |
| 246 | precedes | [0.093916, 0.131519, 0.774564] | [0.996351, 0.001782, 0.001865] |

## Replication and limits

Both the first run and the [independent repeat](token-routing-repeat.json)
solved all 1,536 new-vector cycles in both directions. The predictions
were correct at every step. The fits had different fingerprints. Both
runs reused the same examples. J231 reached 225 forward fourth-hop
targets on the same inputs in its first run.

With “A follows B”, the value vector puts more than 99% of its weight
on B on average. With “B precedes A”, the weight moves to the first
position. Training supplied only the next entity as a target. The
architecture explicitly lets the model copy from any of the three slots.
The encoder and parameter count changed together.

These are two fixed verbs and shuffled three-token clauses with exactly
one successor per entity. Four steps are supplied. A symbolic traversal
also solves this task. The single-step and flipped-verb controls target
different nodes by construction. Neither is a trained four-hop baseline.

The largest saved GPU cosine estimate was 1.000266 in each run, consistent
with reduced precision in normalized dot products. The smallest winning
margin across all arms, steps and directions exceeded 0.618. The CPU
sanity check allows 0.001 overshoot and separately verifies margins and
every argmax. No scores were clipped or changed.
