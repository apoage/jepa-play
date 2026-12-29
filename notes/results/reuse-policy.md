# Round 153 · One learned operation for writing and reading

**The frozen 33-weight rule passed the joint present and missing test. It failed the separate duplicate-key gate.** The same coefficients chose whether to write and whether to accept a candidate. No read labels or further training were used. Exact equality matched or exceeded every learned fit.

## What moved into the model?

[Round 152](keyed-writes.md) learned to compare a prior request with a local key. At the end, Python compared the stored value with each query by exact equality. Here the [same linear gate](../../experiments/reuse_policy.py) evaluates both products. A positive score saves the current value during presentation or accepts a candidate during retrieval. Zero and negative scores skip or abstain. A zero register receives no special treatment.

The raw-outcome fit is primary. It stores 33 FP32 values (132 bytes) plus a 32-coordinate register. The cue, register update, two presentation steps, forced navigation, phase change, candidate requests and interpretation of the binary score remain authored. The [environment](../../experiments/reuse_world.py) executes the chosen commands, including errors. This is operation reuse within a supplied schedule. The same role is served by exact equality, and no autonomous planning claim follows.

## Frozen comparison

Groups require all writes and replies in both orders, over both possible matching positions and an absent key. Scores below give groups out of 64 by fit. Each delay gave identical counts because the gate does not observe the delay. The columns count the same underlying worlds.

| Rule | Joint present and missing | Duplicate key |
|---|---|---|
| Raw outcome | 64 / 64 / 63 | 64 / 64 / 63 |
| Same writes, authored exact read | 64 / 64 / 63 | 64 / 64 / 63 |
| Latent outcome | 53 / 51 / 54 | 61 / 60 / 61 |
| Supervised writes | 64 / 64 / 64 | 64 / 64 / 64 |
| Erased | 0 / 0 / 0 | 0 / 0 / 0 |
| Authored equality | 64 | 64 |

Every primary fit had to reach 58 joint groups per delay, beat erased by 20, lose at most two groups against the same writes with an exact read, make no unsupported returns and never save a missing key. All passed. Separately, duplicates required all 64 groups. In world 772503, fit 13 skipped a requested write. It missed six supported returns on the single-key panel and six on duplicates across orders and delays. It never accepted an unsupported request. Replacing only the read rule with equality left the fault intact.

## Reproduce

Use the original twelve round 152 checkpoints, verified unchanged before and after the run. Development world 11 precedes fresh worlds 772500–772563, delays 1–3. The [runner](../../experiments/reuse_run.py) groups by world identity and reuses a simulator result only for identical write and read command arrays in the same panel. Independent recomputation from the frozen coefficients matched every learned action.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.reuse_run "$KEY_FITS" "$OUTPUT"
```
