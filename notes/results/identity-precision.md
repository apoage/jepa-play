# J176: Identity Projection Precision Check

**Overall:** FAIL | **Backend:** `gpu` (`NVIDIA GeForce RTX 3090`) | **JAX:** `0.12.2`

## Scope & Caveats
- Untrained `Core(Config(state=64))` on synthetic `512x64` inputs (norm `sqrt(2)`), horizon `8`, seeds `1760, 1761, 1762`.
- No training, no goal labels, no J175 rescoring, no global precision change.
- Runtime dynamic basis matrices passed to `jnp.matmul(..., precision=None | HIGHEST)`.
- No hardware mechanism or trained-model claims.

## Gates

| Gate | Result |
|:---|:---|
| `all_finite` | PASS |
| `j174_eye_default_exceeds_1e4` | PASS |
| `matched_default_agrees_j174_le_1e6` | PASS |
| `no_proj_matches_free_le_1e6` | PASS |
| `highest_eye_and_ortho_le_1e4` | FAIL |
| `highest_rank4_standalone_ref_le_1e5` | PASS |
| `rank4_feedback_changes_gt_01` | PASS |

## Per-Seed Rollout Max Abs Delta vs Free (Overall and Step 8)

| Seed | Arm | Max Abs (all steps) | RMS (all steps) | Step 1 Max | Step 8 Max |
|---:|:---|---:|---:|---:|---:|
| 1760 | `j174_eye_default` | 6.177e-03 | 4.400e-04 | 4.478e-04 | 6.177e-03 |
| 1760 | `matched_no_proj` | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 1760 | `matched_eye_default` | 6.177e-03 | 4.400e-04 | 4.478e-04 | 6.177e-03 |
| 1760 | `matched_eye_highest` | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 1760 | `matched_ortho_default` | 1.070e-02 | 1.332e-03 | 5.674e-04 | 1.070e-02 |
| 1760 | `matched_ortho_highest` | 9.629e-04 | 3.610e-05 | 3.576e-07 | 9.629e-04 |
| 1760 | `matched_rank4_default` | 5.697e+00 | 9.677e-01 | 1.105e+00 | 5.697e+00 |
| 1760 | `matched_rank4_highest` | 5.697e+00 | 9.677e-01 | 1.105e+00 | 5.697e+00 |
| 1760 | `matched_default_vs_j174` | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 1761 | `j174_eye_default` | 5.046e-03 | 4.422e-04 | 4.358e-04 | 5.046e-03 |
| 1761 | `matched_no_proj` | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 1761 | `matched_eye_default` | 5.046e-03 | 4.422e-04 | 4.358e-04 | 5.046e-03 |
| 1761 | `matched_eye_highest` | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 1761 | `matched_ortho_default` | 1.099e-02 | 1.356e-03 | 7.019e-04 | 1.099e-02 |
| 1761 | `matched_ortho_highest` | 9.766e-04 | 3.510e-05 | 3.576e-07 | 9.766e-04 |
| 1761 | `matched_rank4_default` | 6.263e+00 | 9.367e-01 | 1.288e+00 | 6.263e+00 |
| 1761 | `matched_rank4_highest` | 6.263e+00 | 9.367e-01 | 1.288e+00 | 6.263e+00 |
| 1761 | `matched_default_vs_j174` | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 1762 | `j174_eye_default` | 4.380e-03 | 4.104e-04 | 4.126e-04 | 4.380e-03 |
| 1762 | `matched_no_proj` | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 1762 | `matched_eye_default` | 4.380e-03 | 4.104e-04 | 4.126e-04 | 4.380e-03 |
| 1762 | `matched_eye_highest` | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 1762 | `matched_ortho_default` | 1.030e-02 | 1.242e-03 | 5.514e-04 | 1.030e-02 |
| 1762 | `matched_ortho_highest` | 7.384e-04 | 3.243e-05 | 3.576e-07 | 7.384e-04 |
| 1762 | `matched_rank4_default` | 5.569e+00 | 8.925e-01 | 1.159e+00 | 5.569e+00 |
| 1762 | `matched_rank4_highest` | 5.569e+00 | 8.925e-01 | 1.159e+00 | 5.569e+00 |
| 1762 | `matched_default_vs_j174` | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |

## Standalone Roundtrip Max Abs Delta

| Seed | Case | Max Abs vs Input | RMS vs Input | Max Abs vs f64 Ref |
|---:|:---|---:|---:|---:|
| 1760 | `eye_default` | 2.424e-04 | 3.650e-05 | - |
| 1760 | `eye_highest` | 0.000e+00 | 0.000e+00 | - |
| 1760 | `ortho_default` | 4.044e-04 | 7.346e-05 | - |
| 1760 | `ortho_highest` | 2.980e-07 | 3.662e-08 | - |
| 1760 | `rank4_default` | 6.852e-01 | 1.711e-01 | 1.419e-04 |
| 1760 | `rank4_highest` | 6.853e-01 | 1.711e-01 | 5.965e-08 |
| 1761 | `eye_default` | 2.420e-04 | 3.661e-05 | - |
| 1761 | `eye_highest` | 0.000e+00 | 0.000e+00 | - |
| 1761 | `ortho_default` | 4.018e-04 | 7.227e-05 | - |
| 1761 | `ortho_highest` | 2.459e-07 | 3.691e-08 | - |
| 1761 | `rank4_default` | 6.677e-01 | 1.713e-01 | 1.436e-04 |
| 1761 | `rank4_highest` | 6.676e-01 | 1.713e-01 | 5.594e-08 |
| 1762 | `eye_default` | 2.423e-04 | 3.656e-05 | - |
| 1762 | `eye_highest` | 0.000e+00 | 0.000e+00 | - |
| 1762 | `ortho_default` | 3.885e-04 | 7.459e-05 | - |
| 1762 | `ortho_highest` | 2.384e-07 | 3.658e-08 | - |
| 1762 | `rank4_default` | 6.285e-01 | 1.713e-01 | 1.675e-04 |
| 1762 | `rank4_highest` | 6.285e-01 | 1.713e-01 | 6.625e-08 |
