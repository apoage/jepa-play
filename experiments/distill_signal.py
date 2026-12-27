"""Relational distillation signal for action-conditioned JEPA (J653).

Adds a pairwise Gram-matrix MSE loss between row-L2-normalized student and
frozen teacher action-conditioned predictions on top of the unchanged
``jepa_play.predictive.loss``.
"""
from __future__ import annotations

import importlib
from types import SimpleNamespace
from typing import Any, Mapping

import jax
import jax.numpy as jnp

DEFAULT_GRAM_WEIGHT: float = 1.0
DEFAULT_NORM_EPS: float = 1e-6


def _get_predictive(predictive: Any = None) -> Any:
    if predictive is not None:
        return predictive
    return importlib.import_module("jepa_play.predictive")


def _row_l2_normalize(x: jax.Array, eps: float = DEFAULT_NORM_EPS) -> jax.Array:
    """Row-wise L2 normalization with smooth epsilon floor."""
    x_f32 = jnp.asarray(x, dtype=jnp.float32)
    norm = jnp.sqrt(jnp.sum(jnp.square(x_f32), axis=-1, keepdims=True) + eps * eps)
    return x_f32 / norm


def teacher_predictions(
    params: Mapping[str, jax.Array],
    data: Mapping[str, Any],
    *,
    predictive: Any = None,
) -> jax.Array:
    """Compute action-conditioned predictions [N, 2, 32] for actions 0 and 1.

    Uses only online context and predictor parameters; never accesses target.
    """
    pred_mod = _get_predictive(predictive)
    h = pred_mod.context(params, data["x"], data["mask"])
    n = h.shape[0]
    a0 = jnp.zeros((n,), dtype=jnp.int32)
    a1 = jnp.ones((n,), dtype=jnp.int32)
    p0 = pred_mod.predict(params, h, a0)
    p1 = pred_mod.predict(params, h, a1)
    return jnp.stack([p0, p1], axis=1)


def gram_mse(
    student_pred: jax.Array,
    teacher_pred: jax.Array,
    eps: float = DEFAULT_NORM_EPS,
) -> jax.Array:
    """MSE between Gram matrices of row-L2-normalized flattened predictions."""
    s_flat = jnp.reshape(jnp.asarray(student_pred, dtype=jnp.float32), (-1, student_pred.shape[-1]))
    t_flat = jnp.reshape(jnp.asarray(teacher_pred, dtype=jnp.float32), (-1, teacher_pred.shape[-1]))
    s_norm = _row_l2_normalize(s_flat, eps=eps)
    t_norm = _row_l2_normalize(t_flat, eps=eps)
    g_s = s_norm @ s_norm.T
    g_t = t_norm @ t_norm.T
    return jnp.mean(jnp.square(g_s - g_t))


def loss(
    params: dict[str, jax.Array],
    target: dict[str, jax.Array],
    batch: Mapping[str, Any],
    key: jax.Array,
    *,
    arm: str,
    weight: float = DEFAULT_GRAM_WEIGHT,
    eps: float = DEFAULT_NORM_EPS,
    predictive: Any = None,
) -> jax.Array:
    """Compute unchanged predictive.loss plus Gram MSE distillation for arm='jepa'."""
    pred_mod = _get_predictive(predictive)
    base = pred_mod.loss(params, target, batch, key, arm=arm)
    if arm != "jepa":
        return base
    student = teacher_predictions(params, batch, predictive=pred_mod)
    teacher = jax.lax.stop_gradient(jnp.asarray(batch["teacher"], dtype=jnp.float32))
    return base + weight * gram_mse(student, teacher, eps=eps)


def make_model(
    predictive: Any = None,
    *,
    weight: float = DEFAULT_GRAM_WEIGHT,
    eps: float = DEFAULT_NORM_EPS,
) -> SimpleNamespace:
    """Return a duck-typed predictive module forwarding to ``jepa_play.predictive``.

    Exposes the same ``loss(params, target, batch, key, *, arm)`` signature so
    it can be passed directly to ``experiments.predictive_fit.fit_single``.
    """
    pred_mod = _get_predictive(predictive)

    def _loss(
        params: dict[str, jax.Array],
        target: dict[str, jax.Array],
        batch: Mapping[str, Any],
        key: jax.Array,
        *,
        arm: str,
    ) -> jax.Array:
        return loss(
            params,
            target,
            batch,
            key,
            arm=arm,
            weight=weight,
            eps=eps,
            predictive=pred_mod,
        )

    def _teacher_predictions(
        params: Mapping[str, jax.Array],
        data: Mapping[str, Any],
    ) -> jax.Array:
        return teacher_predictions(params, data, predictive=pred_mod)

    attrs: dict[str, Any] = {
        "init": pred_mod.init,
        "initial_target": pred_mod.initial_target,
        "update_target": pred_mod.update_target,
        "encode": pred_mod.encode,
        "context": pred_mod.context,
        "predict": pred_mod.predict,
        "supervised": pred_mod.supervised,
        "loss": _loss,
        "teacher_predictions": _teacher_predictions,
        "count_params": pred_mod.count_params,
        "parameter_counts": pred_mod.parameter_counts,
    }
    for name in (
        "OBS_DIM",
        "ENC_HIDDEN",
        "SUP_HIDDEN",
        "NUM_ACTIONS",
        "ENCODER_KEYS",
        "GRU_KEYS",
        "PRED_KEYS",
        "SUP_KEYS",
    ):
        if hasattr(pred_mod, name):
            attrs[name] = getattr(pred_mod, name)
    return SimpleNamespace(**attrs)
