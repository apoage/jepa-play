"""Recurrent action-conditioned JEPA core for bookmark/return prediction (J752)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import optax

from jepa_play import predictive
from jepa_play.sigreg import sigreg

ARMS = ("jepa", "shuffled", "erased", "supervised")
ACTION_EMB_KEY = "action_emb"
FINAL_ACTION_TAG = 3
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
EMA_DECAY = 0.99
SIGREG_WEIGHT = 0.1
SIGREG_DIRECTIONS = 32


def _init_params(key: jax.Array, width: int) -> dict[str, jax.Array]:
    """Initialize shared predictive core (dropping sup_* keys) plus action_emb (4, 32)."""
    k_core, k_emb = jax.random.split(key)
    raw = predictive.init(k_core, width=width)
    params = {k: v for k, v in raw.items() if k not in predictive.SUP_KEYS}
    params[ACTION_EMB_KEY] = (
        jax.random.normal(k_emb, (4, predictive.OBS_DIM), dtype=jnp.float32) * 0.1
    )
    return params


def _encode_context(
    params: dict[str, jax.Array],
    x: jax.Array,
    actions: jax.Array,
    mask: jax.Array,
    current: jax.Array,
    *,
    erase_actions: bool = False,
) -> jax.Array:
    """Scan encoded history + action embeddings with GRU, then append current with tag 3."""
    x_f = jnp.asarray(x, dtype=jnp.float32)
    mask_b = jnp.asarray(mask, dtype=jnp.bool_)
    if erase_actions:
        act = jnp.zeros_like(jnp.asarray(actions, dtype=jnp.int32))
    else:
        act = jnp.asarray(actions, dtype=jnp.int32)

    enc_x = predictive.encode(params, x_f) + params[ACTION_EMB_KEY][act]
    batch_size = enc_x.shape[0]
    width = params["gru_w_hh"].shape[0]
    h0 = jnp.zeros((batch_size, width), dtype=jnp.float32)

    def body(h: jax.Array, step_inputs: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, None]:
        x_t, m_t = step_inputs
        h_new = predictive._gru_step(params, h, x_t)
        h_out = jnp.where(m_t[:, None], h_new, h)
        return h_out, None

    h_hist, _ = jax.lax.scan(
        body,
        h0,
        (jnp.swapaxes(enc_x, 0, 1), jnp.swapaxes(mask_b, 0, 1)),
    )

    cur_f = jnp.asarray(current, dtype=jnp.float32)
    final_tag = jnp.full((batch_size,), FINAL_ACTION_TAG, dtype=jnp.int32)
    enc_cur = predictive.encode(params, cur_f) + params[ACTION_EMB_KEY][final_tag]
    return predictive._gru_step(params, h_hist, enc_cur)


def _predict_both(params: dict[str, jax.Array], h: jax.Array) -> jax.Array:
    """Predict outcomes for action indices 0 (SAVE) and 1 (RETURN) as [N, 2, 32]."""
    n = h.shape[0]
    a0 = jnp.zeros((n,), dtype=jnp.int32)
    a1 = jnp.ones((n,), dtype=jnp.int32)
    return jnp.stack([predictive.predict(params, h, a0), predictive.predict(params, h, a1)], axis=1)


def _validate_arm(arm: str) -> None:
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm!r}; expected one of {ARMS}")


def fit(
    data: dict[str, jax.Array],
    arm: str,
    seed: int,
    steps: int = 1500,
    width: int = 38,
) -> tuple[dict[str, jax.Array], dict[str, jax.Array], jax.Array]:
    """Train the return core on ``data`` and return ``(params, target, losses)``."""
    _validate_arm(arm)

    x_all = jnp.asarray(data["x"], dtype=jnp.float32)
    actions_all = jnp.asarray(data["actions"], dtype=jnp.int32)
    mask_all = jnp.asarray(data["mask"], dtype=jnp.bool_)
    current_all = jnp.asarray(data["current"], dtype=jnp.float32)
    future_all = jnp.asarray(data["future"], dtype=jnp.float32)
    n_rows = int(x_all.shape[0])

    init_key = jax.random.PRNGKey(seed)
    params = _init_params(init_key, width=width)
    target = predictive.initial_target(params)

    optimizer = optax.adam(LEARNING_RATE)
    opt_state = optimizer.init(params)

    step_keys = jax.random.split(jax.random.PRNGKey(seed + 1), steps)
    erase_actions = arm == "erased"
    shuffle_actions = arm == "shuffled"
    use_supervised = arm == "supervised"

    def loss_fn(
        p: dict[str, jax.Array],
        tgt_enc: dict[str, jax.Array],
        x_b: jax.Array,
        act_b: jax.Array,
        mask_b: jax.Array,
        cur_b: jax.Array,
        fut_b: jax.Array,
        reg_key: jax.Array,
    ) -> jax.Array:
        h = _encode_context(p, x_b, act_b, mask_b, cur_b, erase_actions=erase_actions)
        pred = _predict_both(p, h)
        if use_supervised:
            return jnp.mean((pred - fut_b) ** 2)
        tgt = jax.lax.stop_gradient(predictive.encode(tgt_enc, fut_b))
        mse = jnp.mean((pred - tgt) ** 2)
        online_future = predictive.encode(p, fut_b).reshape(-1, predictive.OBS_DIM)
        reg = sigreg(online_future, reg_key, directions=SIGREG_DIRECTIONS)
        return mse + SIGREG_WEIGHT * reg

    def train_step(
        carry: tuple[dict[str, jax.Array], dict[str, jax.Array], optax.OptState],
        step_key: jax.Array,
    ) -> tuple[tuple[dict[str, jax.Array], dict[str, jax.Array], optax.OptState], jax.Array]:
        p, tgt_enc, state = carry
        k_batch, k_shuf, k_reg = jax.random.split(step_key, 3)
        idx = jax.random.randint(k_batch, (BATCH_SIZE,), 0, n_rows)

        x_b = x_all[idx]
        act_b = actions_all[idx]
        mask_b = mask_all[idx]
        cur_b = current_all[idx]
        fut_b = future_all[idx]

        if shuffle_actions:
            perm = jax.random.permutation(k_shuf, BATCH_SIZE)
            # Donor padding must never turn into an executed SAVE.
            act_b = jnp.where(mask_b & mask_b[perm], act_b[perm], act_b)

        loss_val, grads = jax.value_and_grad(loss_fn)(
            p, tgt_enc, x_b, act_b, mask_b, cur_b, fut_b, k_reg
        )
        updates, new_state = optimizer.update(grads, state, p)
        new_p = optax.apply_updates(p, updates)
        new_tgt = predictive.update_target(tgt_enc, new_p, decay=EMA_DECAY)
        return (new_p, new_tgt, new_state), loss_val

    (params, target, _), losses = jax.lax.scan(
        train_step, (params, target, opt_state), step_keys
    )
    return params, target, losses


def forecast(params, x, actions, mask, current, *, arm="jepa"):
    """Predict SAVE and RETURN latents using only visible history and online weights."""
    _validate_arm(arm)
    h = _encode_context(params, x, actions, mask, current, erase_actions=(arm == "erased"))
    return _predict_both(params, h)


def predict(
    params: dict[str, jax.Array],
    target: dict[str, jax.Array],
    data: dict[str, jax.Array],
    arm: str,
) -> tuple[jax.Array, jax.Array]:
    """Run inference on ``data`` and return ``(predictions, targets)`` of shape ``[N, 2, 32]``."""
    preds = forecast(params, data["x"], data["actions"], data["mask"], data["current"], arm=arm)
    future = jnp.asarray(data["future"], dtype=jnp.float32)
    if arm == "supervised":
        targets = future
    else:
        targets = predictive.encode(target, future)
    return preds, targets
