"""J570-vector-cell: Vector write and comparison recurrent policy cell.

Extends the canonical 7-action aligned FP32 recurrent policy
(``jepa_play.policy_step.step``) with an optional vector-state write and
comparison pathway inspired by J566.

Arms:
- ``"dense"``: unmodified ``jepa_play.policy_step.step`` (15,727 params).
- ``"vector"``: adds ``eq_*`` vector write and comparison params (16,074 params).
- ``"scramble"``: same schema as ``"vector"``, but rolls ``g`` by 1 along the
  last axis inside the second comparison dot product only.

All public functions preserve arbitrary leading batch dimensions (scalar
``(78,)`` / ``(32,)`` as well as batched ``(..., 78)`` / ``(..., 32)``).
Call ``validate(params, arm)`` outside ``jax.jit``.
"""

from __future__ import annotations

from typing import Mapping

import jax
import jax.numpy as jnp
import numpy as np

from jepa_play import policy_step, read_action, recurrent

ARMS: tuple[str, ...] = ("dense", "vector", "scramble")
VEC_DIM: int = 32
ALIGNED_ROWS: int = policy_step.ALIGNED_ROWS  # 64
CTRL_HIDDEN_DIM: int = recurrent.HIDDEN_DIM - ALIGNED_ROWS  # 24
HIDDEN_DIM: int = recurrent.HIDDEN_DIM  # 88

EXTRA_PARAM_SHAPES: dict[str, tuple[int, ...]] = {
    "eq_mrho": (VEC_DIM,),
    "eq_ws": (CTRL_HIDDEN_DIM, 2),
    "eq_wlam": (HIDDEN_DIM,),
    "eq_wc": (HIDDEN_DIM,),
    "eq_wg": (HIDDEN_DIM,),
    "eq_blam": (1,),
    "eq_bc": (1,),
    "eq_bg": (1,),
}

DENSE_PARAM_SHAPES: dict[str, tuple[int, ...]] = dict(read_action.PARAM_SHAPES)
VECTOR_PARAM_SHAPES: dict[str, tuple[int, ...]] = {
    **DENSE_PARAM_SHAPES,
    **EXTRA_PARAM_SHAPES,
}

DENSE_TOTAL_PARAMS: int = sum(
    int(np.prod(shape)) for shape in DENSE_PARAM_SHAPES.values()
)  # 15727
VECTOR_TOTAL_PARAMS: int = sum(
    int(np.prod(shape)) for shape in VECTOR_PARAM_SHAPES.values()
)  # 16074


def _check_arm(arm: str) -> None:
    if arm not in ARMS:
        raise ValueError(f"Unsupported arm {arm!r}; expected one of {ARMS}")


def _split_base(params: Mapping[str, jax.Array]) -> dict[str, jax.Array]:
    return {k: params[k] for k in read_action.PARAM_SHAPES}


def init(
    params: Mapping[str, jax.Array],
    arm: str,
) -> dict[str, jax.Array]:
    """Return a flat FP32 parameter dict initialized for ``arm``."""
    _check_arm(arm)
    base = _split_base(params)
    read_action.validate_params(base)
    policy_step.validate_alignment(base)

    out = {k: jnp.asarray(base[k], dtype=jnp.float32) for k in DENSE_PARAM_SHAPES}
    if arm == "dense":
        return out

    out["eq_mrho"] = jnp.full((VEC_DIM,), -3.0, dtype=jnp.float32)
    out["eq_ws"] = jnp.zeros((CTRL_HIDDEN_DIM, 2), dtype=jnp.float32)
    out["eq_wlam"] = jnp.zeros((HIDDEN_DIM,), dtype=jnp.float32)
    out["eq_wc"] = jnp.zeros((HIDDEN_DIM,), dtype=jnp.float32)
    out["eq_wg"] = jnp.zeros((HIDDEN_DIM,), dtype=jnp.float32)
    out["eq_blam"] = jnp.zeros((1,), dtype=jnp.float32)
    out["eq_bc"] = jnp.asarray([0.1], dtype=jnp.float32)
    out["eq_bg"] = jnp.zeros((1,), dtype=jnp.float32)
    return out


def validate(params: Mapping[str, jax.Array], arm: str) -> None:
    """Validate parameter schema, dtype, finiteness, h0 bound, and alignment.

    Call outside ``jax.jit``.
    """
    _check_arm(arm)
    expected_shapes = (
        DENSE_PARAM_SHAPES if arm == "dense" else VECTOR_PARAM_SHAPES
    )
    expected_keys = set(expected_shapes.keys())
    actual_keys = set(params.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValueError(
            f"Parameter key mismatch for arm {arm!r}: "
            f"missing={missing}, extra={extra}"
        )

    base = _split_base(params)
    read_action.validate_params(base)
    policy_step.validate_alignment(base)

    if arm == "dense":
        return

    for key, expected_shape in EXTRA_PARAM_SHAPES.items():
        arr = params[key]
        if tuple(arr.shape) != expected_shape:
            raise ValueError(
                f"Parameter {key!r} shape {tuple(arr.shape)} != {expected_shape}"
            )
        if arr.dtype != jnp.float32:
            raise ValueError(
                f"Parameter {key!r} dtype {arr.dtype} != float32"
            )
        if not bool(np.all(np.isfinite(np.asarray(arr)))):
            raise ValueError(f"Parameter {key!r} contains non-finite values")


def step(
    params: Mapping[str, jax.Array],
    observation: jax.Array,
    state: jax.Array,
    *,
    arm: str,
) -> recurrent.StepOutput:
    """Pure FP32 single-step update supporting scalar and batched inputs."""
    _check_arm(arm)
    if arm == "dense":
        return policy_step.step(params, observation, state, aligned=True)

    c = observation[..., :VEC_DIM]
    g = observation[..., VEC_DIM : 2 * VEC_DIM]
    g_cmp = jnp.roll(g, shift=1, axis=-1) if arm == "scramble" else g

    rho = jax.nn.sigmoid(params["eq_mrho"])
    s0 = jnp.sum((rho * state) * c, axis=-1, keepdims=True)
    s1 = jnp.sum((rho * state) * g_cmp, axis=-1, keepdims=True)
    s = jnp.concatenate([s0, s1], axis=-1)

    x = jnp.concatenate([observation, state], axis=-1)
    pre = x @ params["w1"].T + params["b1"]
    pre = pre.at[..., ALIGNED_ROWS:].add(s @ params["eq_ws"].T)
    u = jax.nn.relu(pre)

    z = jax.nn.sigmoid(u @ params["wz"].T + params["bz"])
    candidate = jnp.tanh(u @ params["wh"].T + params["bh"])
    h_ctrl = (1.0 - z) * state + z * candidate

    lam = jax.nn.sigmoid(
        jnp.sum(u * params["eq_wlam"], axis=-1, keepdims=True)
        + params["eq_blam"]
    )
    ac = (
        jnp.sum(u * params["eq_wc"], axis=-1, keepdims=True) + params["eq_bc"]
    )
    ag = (
        jnp.sum(u * params["eq_wg"], axis=-1, keepdims=True) + params["eq_bg"]
    )
    h_vec = (1.0 - lam) * state + lam * jnp.tanh(ac * c + ag * g)

    next_state = (1.0 - rho) * h_ctrl + rho * h_vec

    base_logits = next_state @ params["wa"].T + params["ba"]
    read_logit = (
        jnp.sum(next_state * params["read_w"], axis=-1, keepdims=True)
        + params["read_b"]
    )
    logits = jnp.concatenate([base_logits, read_logit], axis=-1)
    penalty = jnp.sum(u[..., :ALIGNED_ROWS], axis=-1)
    logits = logits.at[..., policy_step.ANSWER_INDEX].add(-penalty)

    action = jnp.argmax(logits, axis=-1)
    top2, _ = jax.lax.top_k(logits, 2)
    margin = top2[..., 0] - top2[..., 1]
    segment_latent = jax.lax.stop_gradient(next_state)
    return recurrent.StepOutput(
        state=next_state,
        logits=logits,
        action=action,
        margin=margin,
        segment_latent=segment_latent,
    )
