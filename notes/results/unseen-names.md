# J230: Unseen Names (Entity Code Dependence of Four-Hop Text Transitions)

**Overall gate:** FAIL

## Config

- Seeds: `[244, 245, 246]` (fitted count: `3`)
- Trainable parameters: `82304`
- Entities: `24` (2 sets of 12), cycle length `12`, dim `64`
- Train: `4096` within-set cycles/seed; Test: `512` alternating-set cycles/seed
- Training: Adam `0.001`, `3000` steps, batch `64`, one-hop `1 - cosine` loss
- Arms: `familiar` (J229), `permuted` (within-group 12+12 perm from `seed*1000+6`), `new` (fresh row-normalized 24x64 from `seed*1000+5`), `new_discrete` (diagnostic: 4 discrete nearest-ID feedback steps on `new`).
- Limits: fixed grammar, supplied clause segmentation and start entity, fixed 4-step horizon. Fresh random vectors test code-invariance, not natural language understanding.

## Per-Seed Results

| Seed | Arm | Fwd k1 | Fwd k2 | Fwd k3 | Fwd k4 | Rev k1 | Rev k4 | Both | Single-Upd Ctrl | Flip-Verbs Ctrl | ΔFwd k4 | ΔBoth | Gate |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| 244 | familiar | 1.000 | 0.998 | 0.998 | 0.998 | 0.998 | 0.998 | 0.996 | 0.000 | 0.000 | +0.000 | +0.000 | PASS |
| 244 | permuted | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | +0.002 | +0.004 | PASS |
| 244 | new | 0.447 | 0.223 | 0.119 | 0.111 | 0.461 | 0.096 | 0.006 | 0.045 | 0.080 | -0.887 | -0.990 | FAIL |
| 244 | new_discrete | 0.447 | 0.225 | 0.115 | 0.070 | 0.461 | 0.082 | 0.002 | 0.045 | 0.078 | -0.928 | -0.994 | diag |
| 245 | familiar | 1.000 | 1.000 | 1.000 | 0.998 | 1.000 | 1.000 | 0.998 | 0.000 | 0.000 | +0.000 | +0.000 | PASS |
| 245 | permuted | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.998 | 0.998 | 0.000 | 0.000 | +0.002 | +0.000 | PASS |
| 245 | new | 0.574 | 0.322 | 0.207 | 0.164 | 0.543 | 0.162 | 0.018 | 0.021 | 0.084 | -0.834 | -0.980 | FAIL |
| 245 | new_discrete | 0.574 | 0.314 | 0.186 | 0.154 | 0.543 | 0.148 | 0.014 | 0.021 | 0.074 | -0.844 | -0.984 | diag |
| 246 | familiar | 1.000 | 0.998 | 0.996 | 0.996 | 0.998 | 0.998 | 0.994 | 0.000 | 0.000 | +0.000 | +0.000 | PASS |
| 246 | permuted | 1.000 | 1.000 | 0.996 | 0.998 | 0.998 | 0.996 | 0.994 | 0.000 | 0.000 | +0.002 | +0.000 | PASS |
| 246 | new | 0.445 | 0.221 | 0.146 | 0.090 | 0.469 | 0.082 | 0.002 | 0.047 | 0.064 | -0.906 | -0.992 | FAIL |
| 246 | new_discrete | 0.445 | 0.250 | 0.168 | 0.113 | 0.469 | 0.074 | 0.004 | 0.047 | 0.080 | -0.883 | -0.990 | diag |

## Losses, Fingerprints & Overlap

| Seed | Init Loss | Final Loss | fp_init | fp_trained | fp_after_eval | freeze_ok | max_cos_vs_train | max_abs_cos_vs_train | max_within_new | sym_ceil |
|---:|---:|---:|:---|:---|:---|:---|---:|---:|---:|---:|
| 244 | 0.9980 | 0.0004 | `af9f6f5f7496b3a6` | `b2053bf15368c4b5` | `b2053bf15368c4b5` | `True` | 0.3876 | 0.4607 | 0.3776 | 1.000/1.000 |
| 245 | 1.0030 | 0.0004 | `37ac5a532262ac15` | `70482a53c7d1fbac` | `70482a53c7d1fbac` | `True` | 0.3493 | 0.3493 | 0.3142 | 1.000/1.000 |
| 246 | 1.0202 | 0.0004 | `efffe9a37f4e1e16` | `a5cfd597dfa60e50` | `a5cfd597dfa60e50` | `True` | 0.3915 | 0.3915 | 0.3240 | 1.000/1.000 |

## Replication and interpretation

Each run uses the same 1,536 cycles. The [repeat](unseen-names-repeat.json)
retrained the model. Counts are separate, with the first run listed first.

| Entity vectors | Forward step 1 | Forward step 4 | Reverse step 4 | Both at step 4 |
|---|---:|---:|---:|---:|
| Familiar | 1536 / 1536 | 1532 / 1532 | 1534 / 1534 | 1530 / 1530 |
| Reassigned within groups | 1536 / 1536 | 1535 / 1535 | 1533 / 1533 | 1532 / 1532 |
| Fresh | 751 / 750 | 187 / 189 | 174 / 175 | 13 / 13 |
| Fresh with discrete feedback | 751 / 750 | 173 / 172 | 156 / 155 | 10 / 11 |

All test links cross groups. All training links stay within one group.
Reassigning familiar vectors preserves that split. The first update already
fails on about half the fresh-vector queries. Replacing each predicted state
with its nearest entity vector does not restore four-step performance.
This exposes a dependence on the training vocabulary. The experiment alone
cannot separate failures of attention from failures to produce a usable
next vector. It tests arbitrary new codes under the same two verb templates.
