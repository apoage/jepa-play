"""Linear ridge readout and strict paired metrics for late-goal diagnostics (J536).

Fits a centered FP32 ridge regression on action-conditioned branch-difference
vectors with no goal input or policy labels.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

RIDGE_PENALTY = 0.001


def _validate_array(arr: jnp.ndarray | np.ndarray, name: str) -> None:
    if arr.ndim != 3 or arr.shape[1] != 2 or arr.shape[2] != 32:
        raise ValueError(
            f"{name} must have shape [n, 2, 32], got {tuple(arr.shape)}"
        )
    if arr.shape[0] <= 0:
        raise ValueError(f"{name} must be non-empty, got shape {tuple(arr.shape)}")


def predict(train_x, train_y, test_x) -> jnp.ndarray:
    """Fit centered FP32 ridge regression (penalty 0.001 on unnormalized Gram) and predict.

    Args:
        train_x: Array of shape [n_train, 2, 32].
        train_y: Array of shape [n_train, 2, 32].
        test_x: Array of shape [n_test, 2, 32].

    Returns:
        JAX FP32 array of shape [n_test, 2, 32].
    """
    tx = jnp.asarray(train_x, dtype=jnp.float32)
    ty = jnp.asarray(train_y, dtype=jnp.float32)
    ex = jnp.asarray(test_x, dtype=jnp.float32)

    _validate_array(tx, "train_x")
    _validate_array(ty, "train_y")
    _validate_array(ex, "test_x")
    if tx.shape[0] != ty.shape[0]:
        raise ValueError(
            f"train_x and train_y must share leading dimension, got {tx.shape[0]} vs {ty.shape[0]}"
        )
    if not (
        bool(jnp.all(jnp.isfinite(tx)))
        and bool(jnp.all(jnp.isfinite(ty)))
        and bool(jnp.all(jnp.isfinite(ex)))
    ):
        raise ValueError("predict inputs must be finite")

    d = tx.shape[-1]
    x_tr = tx.reshape(-1, d)
    y_tr = ty.reshape(-1, d)
    x_te = ex.reshape(-1, d)

    x_mean = jnp.mean(x_tr, axis=0)
    y_mean = jnp.mean(y_tr, axis=0)
    xc = x_tr - x_mean
    yc = y_tr - y_mean

    gram = xc.T @ xc + jnp.asarray(RIDGE_PENALTY, dtype=jnp.float32) * jnp.eye(
        d, dtype=jnp.float32
    )
    rhs = xc.T @ yc
    weights = jnp.linalg.solve(gram, rhs)

    pred = ((x_te - x_mean) @ weights + y_mean).reshape(ex.shape).astype(jnp.float32)
    if not bool(jnp.all(jnp.isfinite(pred))):
        raise ValueError("predict produced non-finite values")
    return pred


def metrics(pred, y) -> dict[str, int | float]:
    """Compute strict paired, cyclically-shifted paired, and rowwise mean cosine metrics.

    Args:
        pred: Array of shape [n, 2, 32].
        y: Array of shape [n, 2, 32].

    Returns:
        JSON-safe dict with keys: n, paired, shifted, mean_cosine.
    """
    p = np.asarray(pred, dtype=np.float32)
    target = np.asarray(y, dtype=np.float32)

    _validate_array(p, "pred")
    _validate_array(target, "y")
    if p.shape != target.shape:
        raise ValueError(f"pred and y shapes must match, got {p.shape} vs {target.shape}")
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(target))):
        raise ValueError("metrics inputs must be finite")

    n = int(p.shape[0])

    dots = np.sum(p * target, axis=-1)
    paired = int(np.sum(np.all(dots > 0.0, axis=1)))

    p_shifted = np.roll(p, 1, axis=0)
    dots_shifted = np.sum(p_shifted * target, axis=-1)
    shifted = int(np.sum(np.all(dots_shifted > 0.0, axis=1)))

    p_flat = p.reshape(-1, p.shape[-1]).astype(np.float64)
    y_flat = target.reshape(-1, target.shape[-1]).astype(np.float64)
    p_norm = np.linalg.norm(p_flat, axis=-1)
    y_norm = np.linalg.norm(y_flat, axis=-1)
    denom = p_norm * y_norm
    cos = np.zeros_like(denom, dtype=np.float64)
    valid = denom > 0.0
    cos[valid] = np.sum(p_flat[valid] * y_flat[valid], axis=-1) / denom[valid]

    return {
        "n": n,
        "paired": paired,
        "shifted": shifted,
        "mean_cosine": float(np.mean(cos)),
    }
