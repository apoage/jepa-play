# J263-blind-control: Gate B One-Shot Controller Pilot

- **Verdict:** `PASS`
- **Primary pass:** `True`
- **Controls OK:** `True`
- **State dependence evidence:** `True`
- **Framework:** `jax 0.12.2` (`float32`, devices: `cpu`)
- **Architecture:** 15694 params, packed view dim 78, state dim 32
- **Seeds:** [1101, 1102, 1103] (128 base pairs / 256 mirrored pairs per stratum)
- **Authored hash:** `e2a692c6aa1ada666bf05577adb90d1e08c15e36a88f22431e6b27bfc1336bb4`
- **Glorot hash (seed 1061):** `3ecb79a3d38c6ab892f2b53a3ce127bbcfec6404fcc1050a5e3278b060e979bc`
- **Orthogonal hash (seed 1061):** `8a045c876b62326e13e72631a56d01894e112da19325e65cdb0108f1c9312621`

## Return-Challenge Summary

| Seed | Policy | Pair Acc | Quartet Acc | Member Acc | Mean Ops | Return Rate | Timeout | Invalid | Accepted Wrong | False Abstain | Min Margin |
|------|--------|----------|-------------|------------|----------|-------------|---------|---------|----------------|---------------|------------|
| 1101 | `authored` | 1.0000 | 1.0000 | 1.0000 | 8.75 | 0.75 | 0 | 0 | 0 | 0 | 9.00 |
| 1101 | `authored_reset_every_step` | 0.0000 | 0.0000 | 0.0000 | 2.00 | 0.00 | 0 | 0 | 0 | 512 | 1.00 |
| 1101 | `authored_reset_after_return` | 0.5000 | 0.0000 | 0.5000 | 6.25 | 0.75 | 0 | 0 | 0 | 256 | 1.00 |
| 1101 | `glorot` | 0.0000 | 0.0000 | 0.0000 | 13.84 | 0.40 | 430 | 947 | 36 | 46 | 0.00 |
| 1101 | `orthogonal` | 0.0000 | 0.0000 | 0.0020 | 3.91 | 0.00 | 83 | 85 | 356 | 72 | 0.00 |
| 1101 | `fixed_left` | 0.5000 | 0.0000 | 0.5000 | 4.50 | 0.00 | 0 | 0 | 0 | 256 | n/a |
| 1101 | `fixed_right` | 0.5000 | 0.0000 | 0.5000 | 4.50 | 0.00 | 0 | 0 | 0 | 256 | n/a |
| 1101 | `scripted` | 1.0000 | 1.0000 | 1.0000 | 8.75 | 0.75 | 0 | 0 | 0 | 0 | n/a |
| 1102 | `authored` | 1.0000 | 1.0000 | 1.0000 | 8.75 | 0.75 | 0 | 0 | 0 | 0 | 9.00 |
| 1102 | `authored_reset_every_step` | 0.0000 | 0.0000 | 0.0000 | 2.00 | 0.00 | 0 | 0 | 0 | 512 | 1.00 |
| 1102 | `authored_reset_after_return` | 0.5000 | 0.0000 | 0.5000 | 6.25 | 0.75 | 0 | 0 | 0 | 256 | 1.00 |
| 1102 | `glorot` | 0.0000 | 0.0000 | 0.0000 | 13.27 | 0.47 | 408 | 660 | 44 | 60 | 0.00 |
| 1102 | `orthogonal` | 0.0000 | 0.0000 | 0.0059 | 3.88 | 0.01 | 82 | 150 | 362 | 65 | 0.00 |
| 1102 | `fixed_left` | 0.5000 | 0.0000 | 0.5000 | 4.50 | 0.00 | 0 | 0 | 0 | 256 | n/a |
| 1102 | `fixed_right` | 0.5000 | 0.0000 | 0.5000 | 4.50 | 0.00 | 0 | 0 | 0 | 256 | n/a |
| 1102 | `scripted` | 1.0000 | 1.0000 | 1.0000 | 8.75 | 0.75 | 0 | 0 | 0 | 0 | n/a |
| 1103 | `authored` | 1.0000 | 1.0000 | 1.0000 | 8.75 | 0.75 | 0 | 0 | 0 | 0 | 9.00 |
| 1103 | `authored_reset_every_step` | 0.0000 | 0.0000 | 0.0000 | 2.00 | 0.00 | 0 | 0 | 0 | 512 | 1.00 |
| 1103 | `authored_reset_after_return` | 0.5000 | 0.0000 | 0.5000 | 6.25 | 0.75 | 0 | 0 | 0 | 256 | 1.00 |
| 1103 | `glorot` | 0.0000 | 0.0000 | 0.0000 | 13.96 | 0.42 | 427 | 778 | 46 | 39 | 0.00 |
| 1103 | `orthogonal` | 0.0000 | 0.0000 | 0.0020 | 5.04 | 0.00 | 118 | 369 | 296 | 97 | 0.00 |
| 1103 | `fixed_left` | 0.5000 | 0.0000 | 0.5000 | 4.50 | 0.00 | 0 | 0 | 0 | 256 | n/a |
| 1103 | `fixed_right` | 0.5000 | 0.0000 | 0.5000 | 4.50 | 0.00 | 0 | 0 | 0 | 256 | n/a |
| 1103 | `scripted` | 1.0000 | 1.0000 | 1.0000 | 8.75 | 0.75 | 0 | 0 | 0 | 0 | n/a |

## Paired Advantage & State Dependence (`return_challenge`)

| Seed | Advantage vs Better Fixed | Drop from Return-Only Reset |
|------|---------------------------|-----------------------------|
| 1101 | +0.5000 | +0.5000 |
| 1102 | +0.5000 | +0.5000 |
| 1103 | +0.5000 | +0.5000 |

## All Strata (`authored`)

| Seed | Stratum | Pair Acc | Quartet Acc | Both Exh. Missing | Acc \| Wrong First | Mean Ops |
|------|---------|----------|-------------|-------------------|-------------------|----------|
| 1101 | `direct` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 5.00 |
| 1101 | `deep` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 6.25 |
| 1101 | `return_challenge` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 8.75 |
| 1102 | `direct` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 5.00 |
| 1102 | `deep` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 6.25 |
| 1102 | `return_challenge` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 8.75 |
| 1103 | `direct` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 5.00 |
| 1103 | `deep` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 6.25 |
| 1103 | `return_challenge` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 8.75 |

## Scope and replay

One author invocation, no evaluation feedback or training. The authored circuit uses 287 nonzero parameters. The script also solves this grammar. The environment supplies the cursor, bookmark, goal vectors, move outcomes, termination and 16-action cap. The network selects each operation from the restricted view and its state. Resetting after return tests state dependence. This pilot establishes neither learned search nor transfer to new grammars. The independent unit is a mirrored quartet.

Protocol deviation. The runner generated balanced presentation tags but ran complete before missing in every pair. Each episode starts fresh. Independent reverse-order replay of 72 development episodes (seed 1001) reproduced every record. The first run also discarded full state traces. Instrumented repeats retained them and matched every original summary metric. RO02 replayed all 36,864 recorded episodes and matched outcomes, accuracy and operation counts.

Run `JAX_PLATFORMS=cpu .venv/bin/python -m experiments.blind_control`. Local logs under `.data/blind-control/results/` contain gzip JSON lines (policy, pair, world, actions, outcomes, observation hash, state hash, margins) and little-endian FP32 states (neural rows only, initial then post-step before reset). The summary hashes uncompressed bytes. Calls count decision steps only, excluding verification.
