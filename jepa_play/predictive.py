"""Standalone recurrent action-conditioned JEPA core (J598).

Encoder: 32 -> 64 GELU -> 32 LayerNorm (trainable scale/bias).
Context: GRU scanning online encodings, updating only where mask is True.
Predictor: linear from h plus two separate action-specific linear matrices.
Supervised head: nonlinear MLP from [h, goal] to 2 action logits.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import optax

from jepa_play.sigreg import sigreg

OBS_DIM = 32
ENC_HIDDEN = 64
SUP_HIDDEN = 32
NUM_ACTIONS = 2
ENCODER_KEYS = (
    "enc_w1",
    "enc_b1",
    "enc_w2",
    "enc_b2",
    "enc_ln_scale",
    "enc_ln_bias",
)
GRU_KEYS = ("gru_w_ih", "gru_w_hh", "gru_b")
PRED_KEYS = ("pred_w_h", "pred_b_h", "pred_w_a", "pred_b_a")
SUP_KEYS = ("sup_w1", "sup_b1", "sup_w2", "sup_b2")


def _glorot(key: jax.Array, shape: tuple[int, ...], fan_in: int, fan_out: int) -> jax.Array:
    limit = jnp.sqrt(6.0 / float(fan_in + fan_out))
    return jax.random.uniform(key, shape, minval=-limit, maxval=limit, dtype=jnp.float32)


def init(key: jax.Array, width: int = 112) -> dict[str, jax.Array]:
    """Initialize flat parameter dictionary for the predictive core."""
    keys = jax.random.split(key, 9)
    return {
        # Encoder: 32 -> 64 GELU -> 32 LayerNorm
        "enc_w1": _glorot(keys[0], (OBS_DIM, ENC_HIDDEN), OBS_DIM, ENC_HIDDEN),
        "enc_b1": jnp.zeros((ENC_HIDDEN,), dtype=jnp.float32),
        "enc_w2": _glorot(keys[1], (ENC_HIDDEN, OBS_DIM), ENC_HIDDEN, OBS_DIM),
        "enc_b2": jnp.zeros((OBS_DIM,), dtype=jnp.float32),
        "enc_ln_scale": jnp.ones((OBS_DIM,), dtype=jnp.float32),
        "enc_ln_bias": jnp.zeros((OBS_DIM,), dtype=jnp.float32),
        # GRU context: input 32, hidden width
        "gru_w_ih": _glorot(keys[2], (OBS_DIM, 3 * width), OBS_DIM, width),
        "gru_w_hh": _glorot(keys[3], (width, 3 * width), width, width),
        "gru_b": jnp.zeros((3 * width,), dtype=jnp.float32),
        # Predictor: linear from h + action-specific matrix/bias for each action
        "pred_w_h": _glorot(keys[4], (width, OBS_DIM), width, OBS_DIM),
        "pred_b_h": jnp.zeros((OBS_DIM,), dtype=jnp.float32),
        "pred_w_a": jnp.stack(
            [
                _glorot(keys[5], (width, OBS_DIM), width, OBS_DIM),
                _glorot(keys[6], (width, OBS_DIM), width, OBS_DIM),
            ],
            axis=0,
        ),
        "pred_b_a": jnp.zeros((NUM_ACTIONS, OBS_DIM), dtype=jnp.float32),
        # Supervised nonlinear head: [h, goal] -> hidden -> 2 logits
        "sup_w1": _glorot(keys[7], (width + OBS_DIM, SUP_HIDDEN), width + OBS_DIM, SUP_HIDDEN),
        "sup_b1": jnp.zeros((SUP_HIDDEN,), dtype=jnp.float32),
        "sup_w2": _glorot(keys[8], (SUP_HIDDEN, NUM_ACTIONS), SUP_HIDDEN, NUM_ACTIONS),
        "sup_b2": jnp.zeros((NUM_ACTIONS,), dtype=jnp.float32),
    }


def initial_target(params: dict[str, jax.Array]) -> dict[str, jax.Array]:
    """Return an encoder-only copy of params for the EMA target encoder."""
    return {k: params[k] for k in ENCODER_KEYS}


def update_target(
    target: dict[str, jax.Array],
    params: dict[str, jax.Array],
    decay: float = 0.99,
) -> dict[str, jax.Array]:
    """EMA update of the encoder-only target dictionary."""
    return {k: decay * target[k] + (1.0 - decay) * params[k] for k in ENCODER_KEYS}


def encode(encoder_or_full_params: dict[str, jax.Array], vectors: jax.Array) -> jax.Array:
    """Encode vectors [..., 32] -> [..., 32] with GELU MLP + LayerNorm."""
    x = jnp.asarray(vectors, dtype=jnp.float32)
    h = jax.nn.gelu(x @ encoder_or_full_params["enc_w1"] + encoder_or_full_params["enc_b1"])
    y = h @ encoder_or_full_params["enc_w2"] + encoder_or_full_params["enc_b2"]
    mean = jnp.mean(y, axis=-1, keepdims=True)
    var = jnp.var(y, axis=-1, keepdims=True)
    normed = (y - mean) / jnp.sqrt(var + 1e-5)
    return normed * encoder_or_full_params["enc_ln_scale"] + encoder_or_full_params["enc_ln_bias"]


def _gru_step(params: dict[str, jax.Array], h: jax.Array, x_t: jax.Array) -> jax.Array:
    width = h.shape[-1]
    ih = x_t @ params["gru_w_ih"] + params["gru_b"]
    hh = h @ params["gru_w_hh"]
    i_r, i_z, i_n = jnp.split(ih, 3, axis=-1)
    h_r, h_z, h_n = jnp.split(hh, 3, axis=-1)
    r = jax.nn.sigmoid(i_r + h_r)
    z = jax.nn.sigmoid(i_z + h_z)
    n = jnp.tanh(i_n + r * h_n)
    return (1.0 - z) * n + z * h


def context(params: dict[str, jax.Array], x: jax.Array, mask: jax.Array) -> jax.Array:
    """Scan online encodings [N, T, 32] with GRU, updating only where mask [N, T] is True."""
    enc = encode(params, x)  # [N, T, 32]
    mask_b = jnp.asarray(mask, dtype=jnp.bool_)
    batch_size = enc.shape[0]
    width = params["gru_w_hh"].shape[0]
    h0 = jnp.zeros((batch_size, width), dtype=jnp.float32)

    def body(h: jax.Array, step_inputs: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, None]:
        x_t, m_t = step_inputs
        h_new = _gru_step(params, h, x_t)
        h_out = jnp.where(m_t[:, None], h_new, h)
        return h_out, None

    h_final, _ = jax.lax.scan(
        body,
        h0,
        (jnp.swapaxes(enc, 0, 1), jnp.swapaxes(mask_b, 0, 1)),
    )
    return h_final


def predict(params: dict[str, jax.Array], h: jax.Array, actions: jax.Array) -> jax.Array:
    """Predict future latent [N, 32] given context h [N, width] and actions int32[N] in {0, 1}."""
    a = jnp.asarray(actions, dtype=jnp.int32)
    base = h @ params["pred_w_h"] + params["pred_b_h"]
    w_a = params["pred_w_a"][a]  # [N, width, 32]
    b_a = params["pred_b_a"][a]  # [N, 32]
    action_delta = jnp.einsum("nw,nwd->nd", h, w_a) + b_a
    return base + action_delta


def supervised(params: dict[str, jax.Array], h: jax.Array, goals: jax.Array) -> jax.Array:
    """Direct goal-conditioned action logits [N, 2] given h [N, width] and raw goals [N, 32]."""
    g = jnp.asarray(goals, dtype=jnp.float32)
    inp = jnp.concatenate([h, g], axis=-1)
    hidden = jax.nn.gelu(inp @ params["sup_w1"] + params["sup_b1"])
    return hidden @ params["sup_w2"] + params["sup_b2"]


def loss(
    params: dict[str, jax.Array],
    target: dict[str, jax.Array],
    batch: dict[str, jax.Array],
    key: jax.Array,
    *,
    arm: str,
) -> jax.Array:
    """Compute scalar loss for arm in {'jepa', 'supervised'}."""
    h = context(params, batch["x"], batch["mask"])
    if arm == "jepa":
        n = h.shape[0]
        a0 = jnp.zeros((n,), dtype=jnp.int32)
        a1 = jnp.ones((n,), dtype=jnp.int32)
        pred = jnp.stack([predict(params, h, a0), predict(params, h, a1)], axis=1)  # [N, 2, 32]
        future = batch["future"]  # [N, 2, 32]
        tgt = jax.lax.stop_gradient(encode(target, future))
        mse = jnp.mean((pred - tgt) ** 2)
        online_future = encode(params, future).reshape(-1, OBS_DIM)
        reg = sigreg(online_future, key, directions=32)
        return mse + 0.1 * reg
    if arm == "supervised":
        goals = batch["goals"]  # [N, 2, 32]
        labels = jnp.asarray(batch["labels"], dtype=jnp.int32)  # [N, 2]
        logits0 = supervised(params, h, goals[:, 0, :])
        logits1 = supervised(params, h, goals[:, 1, :])
        logits = jnp.stack([logits0, logits1], axis=1)  # [N, 2, 2]
        return jnp.mean(optax.softmax_cross_entropy_with_integer_labels(logits, labels))
    raise ValueError(f"Unknown arm: {arm!r}; expected 'jepa' or 'supervised'")


def count_params(params: dict[str, jax.Array]) -> int:
    """Return total scalar parameter count."""
    return int(sum(v.size for v in params.values()))


def parameter_counts(params: dict[str, jax.Array]) -> dict[str, int]:
    """Return per-component and per-arm parameter counts."""
    def _sum(keys: tuple[str, ...]) -> int:
        return int(sum(params[k].size for k in keys if k in params))

    enc = _sum(ENCODER_KEYS)
    gru = _sum(GRU_KEYS)
    pred = _sum(PRED_KEYS)
    sup = _sum(SUP_KEYS)
    return {
        "encoder": enc,
        "gru": gru,
        "predictor": pred,
        "supervised": sup,
        "jepa_active": enc + gru + pred,
        "supervised_active": enc + gru + sup,
        "total": enc + gru + pred + sup,
    }
