# JAX on CUDA 13 beside the working environment (2026-12-22)

**Advice: move to `jax[cuda13]` when the owner agrees. Every check passed and the results are the same within run-to-run noise.**
The live `.venv` was not switched or changed.

## Setup

- Live: `.venv`, jax 0.12.2 with the CUDA 12 plugin (reports CUDA 12.9).
- New: `.venv-cuda13`, jax 0.12.2 with the CUDA 13 plugin (reports CUDA 13.5). Python 3.12.12 in both.
- Every package outside the CUDA set has the same version in both. No PyTorch in either.
- RTX 3090, driver 580.196.07. That driver reports CUDA 13.0, so the 13.5 libraries are newer than the driver. No error came from this.
- Config `smoke/ijepa_smoke.yaml`, seed 0, jepax 97964a9, `XLA_PYTHON_CLIENT_PREALLOCATE=false`, at most 3 CPU cores.
- jepax's own tests in the new environment: 39 passed.

## Same config, two runs in each environment

| | CUDA 12, run 1 | CUDA 12, run 2 | CUDA 13, run 1 | CUDA 13, run 2 |
|---|---|---|---|---|
| Wall time, whole process (s) | 533 | 509 | 456 | 469 |
| Epoch 1 (s), of which probe | 350.0, 91.2 | 338.6, 83.3 | 208.2, 55.0 | 266.3, 79.9 |
| Epoch 2 (s), of which probe | 165.2, 33.2 | 148.2, 21.9 | 133.5, 62.3 | 94.3, 19.8 |
| Mean loss, epoch 1 | 0.12737 | 0.12738 | 0.12736 | 0.12736 |
| Mean loss, epoch 2 | 0.01306 | 0.01304 | 0.01304 | 0.01303 |
| Probe top-1, best head, epoch 1 (%) | 27.14 | 27.16 | 27.94 | 28.42 |
| Probe top-1, best head, epoch 2 (%) | 24.94 | 25.26 | 26.22 | 26.14 |
| Peak VRAM used by JAX (MiB) | 264 | 264 | 264 | 264 |

Epoch 1 includes compiling. Peak VRAM is `peak_bytes_in_use`: JAX's own arrays, without the CUDA context.

- **Loss: same.** All four runs drew the same mask sizes at every step. The mean per-step loss difference is 0.00010 between two CUDA 12
  runs, 0.00010 between two CUDA 13 runs, and 0.00011 across the builds. No two runs are bit-identical, not even in one environment.
- **Probe: no clear difference.** The best-head scores are up to 1.3 points higher on CUDA 13. Two runs each are too few to call that
  real: the 2026-12-21 run on CUDA 12 gave 28.44 and 25.72.

## Speed: not settled

The machine was busy (load average 25 to 170), so wall times mostly measure the other jobs. The same config took 1:52 on 2026-12-21.
The runs were also not interleaved: both CUDA 12 runs came first.

A second test timed only the training step on one fixed batch, 600 steps, in the order 12, 13, 13, 12:

| | CUDA 12 | CUDA 13 | CUDA 13 | CUDA 12 |
|---|---|---|---|---|
| Fastest step (ms) | 8.93 | 7.45 | 5.46 | 7.73 |
| Median step (ms) | 17.69 | 11.82 | 7.92 | 15.35 |

CUDA 13 was not slower in any of these. How much faster it is, if at all, needs a quiet machine.

## Not checked

- That the next JAX release refuses CUDA 12 on this card. That is taken from the README, not tested here.
- bfloat16, larger models, long runs, anything beyond this small config.
- One timing run on CUDA 13 printed a warning, `Delay kernel timed out: measured time has sub-optimal accuracy`. It finished normally.

## If you move

`uv.lock` already pins the same CUDA 13 packages under the `cuda13` extra. Keep the old `.venv` until the new one has done real work.
jepax must be installed with its package metadata: a path file alone fails with `PackageNotFoundError`, because jepax looks up its own version.
