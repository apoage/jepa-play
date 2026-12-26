# J231: Random Bindings (Varying Entity Vocabulary During Training)

**Overall gate:** FAIL

## Config

- Seeds: `[244, 245, 246]` (fitted count: `3`)
- Trainable parameters: `82304`
- Entities: `24` (2 sets of 12), cycle length `12`, dim `64`
- Train: `4096` within-set cycles/seed; Test: `512` alternating-set cycles/seed
- Training: Adam `0.001`, `3000` steps, batch `64`, one-hop `1 - cosine` loss
- Only change vs J230: each training step replaces all 24 entity vectors with one fresh L2-normalized `24x64` table from `default_rng(seed*1000+7)`, shared across the batch and consistent across clauses, start, and target. Verbs stay fixed.
- Arms: `original` (J230 `familiar`, now unseen), `permuted` (within-group 12+12 perm), `new` (fresh from `seed*1000+5`), `new_discrete` (diagnostic: 4 discrete nearest-ID feedback steps on `new`).
- Disclosure: retrospective on reused splits and grammar, fixed verbs, supplied clause segmentation and start entity, fixed 4-step horizon.

## Per-Seed Results

| Seed | Arm | Fwd k1 | Fwd k2 | Fwd k3 | Fwd k4 | Rev k1 | Rev k4 | Both | Single-Upd Ctrl | Flip-Verbs Ctrl | ΔFwd k4 vs J230 new | Gate |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| 244 | original | 0.527 | 0.309 | 0.186 | 0.127 | 0.500 | 0.133 | 0.020 | 0.041 | 0.082 | +0.016 | FAIL |
| 244 | permuted | 0.527 | 0.311 | 0.193 | 0.135 | 0.504 | 0.131 | 0.018 | 0.039 | 0.070 | +0.023 | FAIL |
| 244 | new | 0.525 | 0.314 | 0.193 | 0.123 | 0.502 | 0.111 | 0.014 | 0.039 | 0.080 | +0.012 | FAIL |
| 244 | new_discrete | 0.525 | 0.328 | 0.184 | 0.129 | 0.502 | 0.104 | 0.016 | 0.039 | 0.084 | +0.018 | diag |
| 245 | original | 0.535 | 0.287 | 0.195 | 0.139 | 0.520 | 0.127 | 0.021 | 0.043 | 0.078 | -0.025 | FAIL |
| 245 | permuted | 0.525 | 0.289 | 0.184 | 0.129 | 0.525 | 0.119 | 0.018 | 0.029 | 0.088 | -0.035 | FAIL |
| 245 | new | 0.531 | 0.279 | 0.191 | 0.123 | 0.520 | 0.127 | 0.016 | 0.031 | 0.100 | -0.041 | FAIL |
| 245 | new_discrete | 0.531 | 0.289 | 0.197 | 0.127 | 0.520 | 0.104 | 0.012 | 0.031 | 0.080 | -0.037 | diag |
| 246 | original | 0.980 | 0.594 | 0.342 | 0.201 | 0.980 | 0.197 | 0.039 | 0.000 | 0.000 | +0.111 | FAIL |
| 246 | permuted | 0.977 | 0.576 | 0.342 | 0.221 | 0.967 | 0.188 | 0.027 | 0.000 | 0.000 | +0.131 | FAIL |
| 246 | new | 0.943 | 0.520 | 0.322 | 0.193 | 0.936 | 0.168 | 0.031 | 0.000 | 0.000 | +0.104 | FAIL |
| 246 | new_discrete | 0.943 | 0.881 | 0.812 | 0.773 | 0.936 | 0.754 | 0.584 | 0.000 | 0.000 | +0.684 | diag |

## Losses, Fingerprints & Hashes

| Seed | Init Loss | Final Loss | fp_init | fp_trained | fp_after_eval | freeze_ok | batch_sha256 | tables_sha256 | no_dup_rows |
|---:|---:|---:|:---|:---|:---|:---|:---|:---|:---|
| 244 | 0.9980 | 0.4197 | `af9f6f5f7496b3a6` | `6b26e3fd7dd8d0e3` | `6b26e3fd7dd8d0e3` | `True` | `317f7f1b657e23ec` | `3dcbc8bbc43ed609` | `True` |
| 245 | 1.0095 | 0.4778 | `37ac5a532262ac15` | `f06cbb6ba061cd1a` | `f06cbb6ba061cd1a` | `True` | `245f4ba7bd506bd5` | `00f5d4cbb6c62ca8` | `True` |
| 246 | 1.0496 | 0.1524 | `efffe9a37f4e1e16` | `01b669ad7561438c` | `01b669ad7561438c` | `True` | `d3b13ab56f14dbb5` | `87474cc3e16fba08` | `True` |

## Replication and limits

Both runs failed on every seed. The new vectors yielded 225 of 1,536
correct forward four-hop answers in the first run and 228 in the
[repeat](random-bindings-repeat.json). J230 scored 187 on the same cycles.
Each run trained independently. Their trials overlap completely.

Seed 246 merits a closer look. Its first step reached 483 of 512, then
the fourth step reached only 99. Feeding back the nearest entity after
each step raised that count to 396. The repeat gave 486, 102 and 406.
Seeds 244 and 245 each reached 63 at the fourth step in both runs and
gained at most three answers with discrete feedback. The diagnostic
suggests sensitivity to the intermediate representation on one seed.
It does not explain the poor first steps on the other two.

The primary script (digest prefix 8618e8f6de3a5572) loaded the J230 report
before fitting, earlier than specified. It used the comparison data only
after freezing each fit. The repeat (939d01adf2ac1d6a) delays loading
until all three fits are frozen. Training and thresholds are unchanged.
CPU replay regenerated the minibatches and embedding tables and checked
all training entity rows against the evaluation rows. The no_dup_rows
column itself checks clause overlap only.
