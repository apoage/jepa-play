# J177: Dense Coordinate Roundtrip Check

**Overall:** PASS | **Backend:** `gpu` (`NVIDIA GeForce RTX 3090`) | **JAX:** `0.12.2`

## Scope & Caveats
- Untrained `Core(Config(state=64))` on synthetic `512x64` inputs (norm `sqrt(2)`), horizon `8`, seeds `1760, 1761, 1762`.
- No training, no goal labels, no global precision change; local `jax.enable_x64()` around projection rollouts with float32 predictor inputs and weights, cast to `float32` before feedback.
- `promoted_f64_ortho` is descriptive only.
- Fixed `HIGHEST` precision on both projection matmuls.

## Gates

| Gate | Result |
|:---|:---|
| `all_finite` | PASS |
| `native_cast_matches_j176` | PASS |
| `f32_ortho_feedback_gt_1e4` | PASS |
| `no_proj_matches_free_le_1e6` | PASS |
| `native_f64_ortho_and_eye_le_1e4` | PASS |
| `native_rank4_standalone_ref_le_1e5` | PASS |
| `native_rank4_feedback_changes_gt_01` | PASS |

## Per-Seed Rollout Max Abs Delta vs Free

| Seed | Arm | Max Abs (all steps) | RMS (all steps) | Step 1 Max | Step 8 Max |
|---:|:---|---:|---:|---:|---:|
| 1760 | `no_proj` | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 1760 | `f32_ortho` | 9.629e-04 | 3.610e-05 | 3.576e-07 | 9.629e-04 |
| 1760 | `promoted_f64_ortho` | 8.784e-04 | 1.931e-05 | 5.960e-08 | 8.769e-04 |
| 1760 | `native_f64_ortho` | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 1760 | `f64_eye` | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 1760 | `native_f64_rank4` | 5.697e+00 | 9.677e-01 | 1.105e+00 | 5.697e+00 |
| 1761 | `no_proj` | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 1761 | `f32_ortho` | 9.766e-04 | 3.510e-05 | 3.576e-07 | 9.766e-04 |
| 1761 | `promoted_f64_ortho` | 6.786e-04 | 2.092e-05 | 5.960e-08 | 6.786e-04 |
| 1761 | `native_f64_ortho` | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 1761 | `f64_eye` | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 1761 | `native_f64_rank4` | 6.263e+00 | 9.367e-01 | 1.288e+00 | 6.263e+00 |
| 1762 | `no_proj` | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 1762 | `f32_ortho` | 7.384e-04 | 3.243e-05 | 3.576e-07 | 7.384e-04 |
| 1762 | `promoted_f64_ortho` | 6.857e-04 | 1.664e-05 | 5.960e-08 | 6.857e-04 |
| 1762 | `native_f64_ortho` | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 1762 | `f64_eye` | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 1762 | `native_f64_rank4` | 5.569e+00 | 8.925e-01 | 1.159e+00 | 5.569e+00 |

## Standalone Roundtrip Max Abs Delta

| Seed | Arm | Max Abs vs Input | RMS vs Input | Max Abs vs f64 Ref |
|---:|:---|---:|---:|---:|
| 1760 | `f32_ortho` | 2.980e-07 | 3.662e-08 | - |
| 1760 | `promoted_f64_ortho` | 2.980e-08 | 6.604e-09 | - |
| 1760 | `native_f64_ortho` | 0.000e+00 | 0.000e+00 | - |
| 1760 | `f64_eye` | 0.000e+00 | 0.000e+00 | - |
| 1760 | `native_f64_rank4` | 6.853e-01 | 1.711e-01 | 1.428e-08 |
| 1761 | `f32_ortho` | 2.459e-07 | 3.691e-08 | - |
| 1761 | `promoted_f64_ortho` | 2.980e-08 | 6.923e-09 | - |
| 1761 | `native_f64_ortho` | 0.000e+00 | 0.000e+00 | - |
| 1761 | `f64_eye` | 0.000e+00 | 0.000e+00 | - |
| 1761 | `native_f64_rank4` | 6.676e-01 | 1.713e-01 | 7.448e-09 |
| 1762 | `f32_ortho` | 2.384e-07 | 3.658e-08 | - |
| 1762 | `promoted_f64_ortho` | 2.980e-08 | 6.520e-09 | - |
| 1762 | `native_f64_ortho` | 0.000e+00 | 0.000e+00 | - |
| 1762 | `f64_eye` | 0.000e+00 | 0.000e+00 | - |
| 1762 | `native_f64_rank4` | 6.285e-01 | 1.713e-01 | 9.344e-09 |
