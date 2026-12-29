"""Noisy post-action effect sensor for J923/J925 (NumPy only)."""

from __future__ import annotations

import numpy as np

PROJ_SEED = 923000
TRAIN_SEED = 923001
DIM_IN = 32
DIM_OUT = 8
SLOTS = 2
TRAIN_BATCH = 512
NOISE_SD = 0.02
UNIT_TOL = 1e-4


def _validate_unit_pair(arr: np.ndarray, name: str) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim != 3 or x.shape[1] != SLOTS or x.shape[2] != DIM_IN:
        raise ValueError(
            f"{name} must have shape (B, {SLOTS}, {DIM_IN}), got {x.shape}"
        )
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must contain only finite values")
    norms = np.linalg.norm(x, axis=-1)
    if np.any(norms == 0.0):
        raise ValueError(f"{name} must not contain zero-norm slots")
    if not np.allclose(norms, 1.0, atol=UNIT_TOL):
        raise ValueError(f"{name} slots must be unit-normalized (tol={UNIT_TOL})")
    return x


def _validate_obs(
    arr: np.ndarray, name: str, expected_batch: int | None = None
) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim != 3 or x.shape[1] != SLOTS or x.shape[2] != DIM_OUT:
        raise ValueError(
            f"{name} must have shape (B, {SLOTS}, {DIM_OUT}), got {x.shape}"
        )
    if expected_batch is not None and x.shape[0] != expected_batch:
        raise ValueError(
            f"{name} batch size {x.shape[0]} does not match expected {expected_batch}"
        )
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must contain only finite values")
    return x


def projection() -> np.ndarray:
    """Return fixed float32 [32, 8] Gaussian projection matrix scaled by 1/sqrt(8)."""
    rng = np.random.default_rng(PROJ_SEED)
    return rng.standard_normal((DIM_IN, DIM_OUT)).astype(np.float32) / np.float32(
        np.sqrt(DIM_OUT)
    )


def observe(actual: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """Map unit pair [B, 2, 32] through projection() plus pre-scaled noise [B, 2, 8]."""
    actual_f32 = _validate_unit_pair(actual, "actual")
    noise_f32 = _validate_obs(noise, "noise", expected_batch=actual_f32.shape[0])
    proj = projection()
    return (actual_f32 @ proj + noise_f32).astype(np.float32)


def residual(predicted: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Return float32 [B] MSE over the two slots and projection channels."""
    pred_f32 = _validate_obs(predicted, "predicted")
    obs_f32 = _validate_obs(observed, "observed", expected_batch=pred_f32.shape[0])
    diff = pred_f32 - obs_f32
    return np.mean(diff * diff, axis=(1, 2)).astype(np.float32)


def train() -> tuple[np.ndarray, np.ndarray]:
    """Generate 512 synthetic worlds and return (residual [512], distortion [512])."""
    rng = np.random.default_rng(TRAIN_SEED)
    raw = rng.standard_normal((TRAIN_BATCH, SLOTS, DIM_IN)).astype(np.float32)
    norms = np.linalg.norm(raw, axis=-1, keepdims=True)
    pair = (raw / norms).astype(np.float32)

    predicted = pair[:, ::-1, :]
    swapped = rng.random(TRAIN_BATCH) < 0.5
    actual = np.where(swapped[:, None, None], pair[:, ::-1, :], pair).astype(np.float32)

    noise = rng.normal(0.0, NOISE_SD, size=(TRAIN_BATCH, SLOTS, DIM_OUT)).astype(
        np.float32
    )
    observed = observe(actual, noise)
    predicted_obs = (predicted @ projection()).astype(np.float32)
    res = residual(predicted_obs, observed)
    distortion = np.mean(
        np.sum((predicted - actual) ** 2, axis=-1), axis=-1
    ).astype(np.float32)
    return res, distortion
