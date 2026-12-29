"""Minimal learned write-gate recurrent predictor (J764)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import optax

ARMS = ("learned", "erased", "shuffled")
NUM_ACTIONS = 6
VEC_DIM = 32
BATCH_SIZE = 128
LEARNING_RATE = 0.03


def _validate_arm(arm: str) -> None:
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm!r}; expected one of {ARMS}")


def predict(
    logits: jax.Array,
    x: jax.Array,
    actions: jax.Array,
    mask: jax.Array,
) -> jax.Array:
    """Run the 6-logit scalar write-gate recurrence and return final state ``[B, 32]``.

    Only valid (``mask=True``) steps update the state via
    ``z = (1 - g) * z + g * x`` with ``g = sigmoid(logits[action])``.
    Masked steps preserve ``z`` unchanged. Initial state is zeros.
    """
    logits_f = jnp.asarray(logits, dtype=jnp.float32)
    x_f = jnp.asarray(x, dtype=jnp.float32)
    act_i = jnp.asarray(actions, dtype=jnp.int32)
    mask_b = jnp.asarray(mask, dtype=jnp.bool_)

    z0 = jnp.zeros((x_f.shape[0], x_f.shape[2]), dtype=jnp.float32)

    def body(
        z: jax.Array,
        step_inputs: tuple[jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, None]:
        x_t, a_t, m_t = step_inputs
        g = jax.nn.sigmoid(logits_f[a_t])[:, None]
        z_new = (1.0 - g) * z + g * x_t
        z_out = jnp.where(m_t[:, None], z_new, z)
        return z_out, None

    z_final, _ = jax.lax.scan(
        body,
        z0,
        (
            jnp.swapaxes(x_f, 0, 1),
            jnp.swapaxes(act_i, 0, 1),
            jnp.swapaxes(mask_b, 0, 1),
        ),
    )
    return z_final


def fit(
    x: jax.Array,
    actions: jax.Array,
    mask: jax.Array,
    target: jax.Array,
    seed: int,
    arm: str,
    steps: int = 1500,
) -> tuple[jax.Array, jax.Array]:
    """Fit 6 FP32 write-gate logits with Adam (lr=0.03, batch=128 with replacement).

    Loss is the mean over batch examples of the sum of squared coordinate errors
    against ``target`` (raw returned vector). All three arms draw identical batch
    indices for a given ``seed`` and ``steps``.
    """
    _validate_arm(arm)

    x_all = jnp.asarray(x, dtype=jnp.float32)
    act_all = jnp.asarray(actions, dtype=jnp.int32)
    mask_all = jnp.asarray(mask, dtype=jnp.bool_)
    tgt_all = jnp.asarray(target, dtype=jnp.float32)
    n_rows = int(x_all.shape[0])

    logits = jnp.zeros((NUM_ACTIONS,), dtype=jnp.float32)
    optimizer = optax.adam(LEARNING_RATE)
    opt_state = optimizer.init(logits)
    step_keys = jax.random.split(jax.random.PRNGKey(seed), steps)

    erase_actions = arm == "erased"
    shuffle_actions = arm == "shuffled"

    def loss_fn(
        p: jax.Array,
        x_b: jax.Array,
        act_b: jax.Array,
        mask_b: jax.Array,
        tgt_b: jax.Array,
    ) -> jax.Array:
        pred = predict(p, x_b, act_b, mask_b)
        return jnp.mean(jnp.sum((pred - tgt_b) ** 2, axis=-1))

    def train_step(
        carry: tuple[jax.Array, optax.OptState],
        step_key: jax.Array,
    ) -> tuple[tuple[jax.Array, optax.OptState], jax.Array]:
        p, state = carry
        k_batch, k_shuf = jax.random.split(step_key)
        idx = jax.random.randint(k_batch, (BATCH_SIZE,), 0, n_rows)

        x_b = x_all[idx]
        act_b = act_all[idx]
        mask_b = mask_all[idx]
        tgt_b = tgt_all[idx]

        if erase_actions:
            act_b = jnp.zeros_like(act_b)
        elif shuffle_actions:
            perm = jax.random.permutation(k_shuf, BATCH_SIZE)
            act_b = jnp.where(mask_b & mask_b[perm], act_b[perm], act_b)

        loss_val, grads = jax.value_and_grad(loss_fn)(p, x_b, act_b, mask_b, tgt_b)
        updates, new_state = optimizer.update(grads, state, p)
        new_p = optax.apply_updates(p, updates)
        return (new_p, new_state), loss_val

    (logits, _), losses = jax.lax.scan(train_step, (logits, opt_state), step_keys)
    return logits, losses
