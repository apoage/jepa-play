"""Action-conditioned effect predictor in pure JAX FP32 (J829).

Independent of the J826 world generator. Exposes:
- init(seed, width=24) -> state
- step(state, x, y, a, arm) -> (state, loss)
- infer(state, x, ablate=False) -> (logits[B, 2], latents[B, 2, width])
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

VALID_ARMS = ("forecast", "direct", "shuffled")


class EffectPredictorState(NamedTuple):
    params: dict
    ema_target_params: dict
    opt_state: optax.OptState
    step_count: jax.Array
    width: int


def _init_linear(key: jax.Array, in_dim: int, out_dim: int) -> dict:
    std = jnp.sqrt(2.0 / float(in_dim + out_dim)).astype(jnp.float32)
    w = jax.random.normal(key, (in_dim, out_dim), dtype=jnp.float32) * std
    b = jnp.zeros((out_dim,), dtype=jnp.float32)
    return {"w": w, "b": b}


def _init_mlp(key: jax.Array, in_dim: int, hidden_dim: int, out_dim: int) -> dict:
    k1, k2 = jax.random.split(key)
    return {
        "l1": _init_linear(k1, in_dim, hidden_dim),
        "l2": _init_linear(k2, hidden_dim, out_dim),
    }


def _mlp(params: dict, x: jax.Array) -> jax.Array:
    h = jax.nn.gelu(x @ params["l1"]["w"] + params["l1"]["b"])
    return h @ params["l2"]["w"] + params["l2"]["b"]


def _make_optimizer(lr: float = 3e-3) -> optax.GradientTransformation:
    return optax.adam(learning_rate=lr)


def init(seed: int, width: int = 24) -> EffectPredictorState:
    """Initialize FP32 predictor parameters, EMA target encoder, and optimizer state."""
    key = jax.random.PRNGKey(seed)
    k_ctx, k_pred, k_out, k_head = jax.random.split(key, 4)

    ctx_params = _init_mlp(k_ctx, in_dim=3, hidden_dim=width, out_dim=width)
    # Action-conditioned predictor: takes [context, action_onehot(2)] -> latent(width)
    pred_params = _init_mlp(k_pred, in_dim=width + 2, hidden_dim=width, out_dim=width)
    # Outcome encoder: encodes observed pair of signs [2] -> latent(width)
    outcome_params = _init_mlp(k_out, in_dim=2, hidden_dim=width, out_dim=width)
    # Scalar agreement head: latent(width) -> logit(1)
    head_params = _init_linear(k_head, in_dim=width, out_dim=1)

    params = {
        "ctx": ctx_params,
        "pred": pred_params,
        "outcome": outcome_params,
        "head": head_params,
    }
    ema_target_params = jax.tree.map(lambda p: p.copy(), outcome_params)
    opt_state = _make_optimizer().init(params)
    return EffectPredictorState(
        params=params,
        ema_target_params=ema_target_params,
        opt_state=opt_state,
        step_count=jnp.asarray(0, dtype=jnp.int32),
        width=int(width),
    )


def _predict_both(params: dict, x: jax.Array) -> jax.Array:
    """Compute context and action-conditioned predicted latents for both candidates."""
    # x: [B, 2, 3]
    ctx = _mlp(params["ctx"], x)  # [B, 2, width]
    action_ids = jnp.broadcast_to(jnp.arange(2, dtype=jnp.int32)[None, :], (x.shape[0], 2))
    action_oh = jax.nn.one_hot(action_ids, num_classes=2, dtype=jnp.float32)  # [B, 2, 2]
    pred_in = jnp.concatenate([ctx, action_oh], axis=-1)  # [B, 2, width + 2]
    return _mlp(params["pred"], pred_in)  # [B, 2, width]


def _head_logits(head_params: dict, latents: jax.Array) -> jax.Array:
    """Decode agreement logits [B, 2] from predicted latents [B, 2, width] only."""
    return jnp.squeeze(latents @ head_params["w"] + head_params["b"], axis=-1)


def _variance_floor_loss(z: jax.Array, floor: float = 1.0, eps: float = 1e-4) -> jax.Array:
    """VICReg-style variance floor anti-collapse term on a [B, width] batch of latents."""
    std = jnp.sqrt(jnp.var(z, axis=0) + eps)
    return jnp.mean(jax.nn.relu(floor - std))


def infer(
    state: EffectPredictorState,
    x: jax.Array,
    ablate: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Run inference using candidate inputs x only (no observed outcomes).

    Returns (logits[B, 2], latents[B, 2, width]).
    When ablate=True, swaps predicted action latents before the agreement head.
    """
    x = jnp.asarray(x, dtype=jnp.float32)
    latents = _predict_both(state.params, x)
    if ablate:
        latents = latents[:, jnp.array([1, 0]), :]
    logits = _head_logits(state.params["head"], latents)
    return logits, latents


def step(
    state: EffectPredictorState,
    x: jax.Array,
    y: jax.Array,
    a: jax.Array,
    arm: str = "forecast",
    ema_decay: float = 0.99,
    var_weight: float = 0.1,
) -> tuple[EffectPredictorState, jax.Array]:
    """Perform one pure optimization step. JIT-friendly when `arm` is static.

    Args:
        state: EffectPredictorState
        x: float32 [B, 2, 3] candidate inputs
        y: float32 [B, 2, 2] observed sign pairs; only executed action `a` is used
        a: int32 [B] executed action index in {0, 1}
        arm: "forecast" | "direct" | "shuffled"
    """
    if arm not in VALID_ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {VALID_ARMS}")

    x = jnp.asarray(x, dtype=jnp.float32)
    y = jnp.asarray(y, dtype=jnp.float32)
    a = jnp.asarray(a, dtype=jnp.int32)
    batch_idx = jnp.arange(x.shape[0], dtype=jnp.int32)

    # Observed outcome ONLY for the executed action.
    y_a = y[batch_idx, a]  # [B, 2]
    # Agreement flag derived from executed pair of signs (1 if signs agree, 0 if conflict).
    agree_target = (y_a[:, 0] * y_a[:, 1] >= 0.0).astype(jnp.float32)

    # Stopped EMA target encoder encodes observed pair of signs for executed action.
    target_z = jax.lax.stop_gradient(_mlp(state.ema_target_params, y_a))  # [B, width]
    if arm == "shuffled":
        target_z = jnp.roll(target_z, shift=1, axis=0)

    def loss_fn(params: dict) -> jax.Array:
        latents = _predict_both(params, x)  # [B, 2, width]
        pred_a = latents[batch_idx, a]  # [B, width]
        logits_a = jnp.squeeze(pred_a @ params["head"]["w"] + params["head"]["b"], axis=-1)
        head_loss = jnp.mean(optax.sigmoid_binary_cross_entropy(logits_a, agree_target))

        if arm == "direct":
            return head_loss

        # Prediction loss (MSE) + variance floor anti-collapse on trainable encoder.
        pred_loss = jnp.mean(jnp.square(pred_a - target_z))
        online_z = _mlp(params["outcome"], y_a)
        var_loss = _variance_floor_loss(online_z)
        return head_loss + pred_loss + var_weight * var_loss

    loss, grads = jax.value_and_grad(loss_fn)(state.params)
    optimizer = _make_optimizer()
    updates, new_opt_state = optimizer.update(grads, state.opt_state, state.params)
    new_params = optax.apply_updates(state.params, updates)

    # EMA update of target encoder from trainable outcome encoder.
    new_ema = jax.tree.map(
        lambda ema, p: (ema_decay * ema + (1.0 - ema_decay) * p).astype(jnp.float32),
        state.ema_target_params,
        new_params["outcome"],
    )

    new_state = EffectPredictorState(
        params=new_params,
        ema_target_params=new_ema,
        opt_state=new_opt_state,
        step_count=state.step_count + jnp.asarray(1, dtype=jnp.int32),
        width=state.width,
    )
    return new_state, loss
