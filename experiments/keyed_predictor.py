"""Keyed predictive SAVE gate (J769, Goal #152).

Learns a 33-parameter causal binary SAVE gate (32 weights + scalar bias)
from local elementwise product `key * cue` using straight-through hard writes
over a 2-step register scan: z = (1 - g) * z + g * v.

Arms:
  - 'jepa': online/EMA encoder from jepa_play.predictive + 0.1 * SIGReg.
  - 'raw': direct MSE on raw values with no encoder.
  - 'erased': identical to 'jepa' with cue zeroed in both training and inference.
  - 'supervised': raw gate trained with BCE on (target == value) equality labels.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import optax

from jepa_play import predictive
from jepa_play.sigreg import sigreg

ARMS = ("jepa", "raw", "erased", "supervised")
EMA_DECAY = 0.99
LR = 0.01
BATCH_SIZE = 128
SIGREG_WEIGHT = 0.1
SIGREG_DIRECTIONS = 32


def _gate_logits(params: dict[str, jax.Array], keys: jax.Array, cue: jax.Array, arm: str) -> jax.Array:
    """Compute per-step gate logits [B, 2] from local key * cue features."""
    k = jnp.asarray(keys, dtype=jnp.float32)
    c = jnp.asarray(cue, dtype=jnp.float32)
    if arm == "erased":
        c = jnp.zeros_like(c)
    feats = k * c[:, None, :]
    return jnp.einsum("btd,d->bt", feats, params["gate_w"]) + params["gate_b"]


def _straight_through_gate(logits: jax.Array) -> jax.Array:
    """Hard forward (> 0 -> 1, ties -> 0) with sigmoid straight-through derivative."""
    hard = (logits > 0.0).astype(jnp.float32)
    soft = jax.nn.sigmoid(logits)
    return soft + jax.lax.stop_gradient(hard - soft)


def _scan_register(g: jax.Array, v: jax.Array) -> jax.Array:
    """Scan z = (1 - g) * z + g * v from zero over T=2 steps."""
    batch_size, _, dim = v.shape
    z0 = jnp.zeros((batch_size, dim), dtype=jnp.float32)

    def body(z: jax.Array, step_inputs: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, None]:
        g_t, v_t = step_inputs
        z_next = (1.0 - g_t[:, None]) * z + g_t[:, None] * v_t
        return z_next, None

    z_final, _ = jax.lax.scan(
        body,
        z0,
        (jnp.swapaxes(g, 0, 1), jnp.swapaxes(v, 0, 1)),
    )
    return z_final


def _loss_fn(
    params: dict[str, jax.Array],
    ema: dict[str, jax.Array] | None,
    keys: jax.Array,
    cue: jax.Array,
    values: jax.Array,
    target: jax.Array,
    sig_key: jax.Array,
    arm: str,
) -> jax.Array:
    """Compute scalar loss for one batch under the given arm."""
    logits = _gate_logits(params, keys, cue, arm)
    if arm == "supervised":
        labels = jnp.all(values == target[:, None, :], axis=-1).astype(jnp.float32)
        return jnp.mean(optax.sigmoid_binary_cross_entropy(logits, labels))

    g = _straight_through_gate(logits)
    if arm == "raw":
        z = _scan_register(g, values)
        return jnp.mean((z - target) ** 2)

    if arm in ("jepa", "erased"):
        v_online = predictive.encode(params, values)
        z = _scan_register(g, v_online)
        assert ema is not None
        tgt = jax.lax.stop_gradient(predictive.encode(ema, target))
        mse = jnp.mean((z - tgt) ** 2)
        online_flat = v_online.reshape(-1, predictive.OBS_DIM)
        reg = sigreg(online_flat, sig_key, directions=SIGREG_DIRECTIONS)
        return mse + SIGREG_WEIGHT * reg

    raise ValueError(f"Unknown arm: {arm!r}; expected one of {ARMS}")


def _init_params(seed: int, arm: str) -> tuple[dict[str, jax.Array], dict[str, jax.Array] | None]:
    """Initialize 33-parameter zero gate and (for jepa/erased) encoder-only params."""
    params: dict[str, jax.Array] = {
        "gate_w": jnp.zeros((predictive.OBS_DIM,), dtype=jnp.float32),
        "gate_b": jnp.zeros((), dtype=jnp.float32),
    }
    if arm in ("jepa", "erased"):
        full = predictive.init(jax.random.PRNGKey(int(seed)))
        enc = predictive.initial_target(full)
        params.update(enc)
        ema = dict(enc)
        return params, ema
    return params, None


def writes(
    params: dict[str, jax.Array],
    keys: jax.Array,
    cue: jax.Array,
    arm: str,
) -> jax.Array:
    """Return causal per-key SAVE decisions as bool [B, 2]; ties skip."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm!r}; expected one of {ARMS}")
    logits = _gate_logits(params, keys, cue, arm)
    return logits > 0.0


def fit(
    keys: jax.Array,
    cue: jax.Array,
    values: jax.Array,
    target: jax.Array,
    seed: int,
    arm: str,
    steps: int = 1500,
) -> tuple[dict[str, jax.Array], dict[str, jax.Array] | None, jax.Array]:
    """Fit the keyed SAVE gate for the given arm and return (params, ema, losses)."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm!r}; expected one of {ARMS}")

    keys_arr = jnp.asarray(keys, dtype=jnp.float32)
    cue_arr = jnp.asarray(cue, dtype=jnp.float32)
    values_arr = jnp.asarray(values, dtype=jnp.float32)
    target_arr = jnp.asarray(target, dtype=jnp.float32)
    n = keys_arr.shape[0]

    params, ema = _init_params(seed, arm)
    optimizer = optax.adam(LR)
    opt_state = optimizer.init(params)

    # Identical batch stream across all arms for a given seed.
    batch_rng, sig_rng = jax.random.split(jax.random.PRNGKey(int(seed) + 769000))

    @jax.jit
    def step_fn(
        p: dict[str, jax.Array],
        e: dict[str, jax.Array] | None,
        o_state: optax.OptState,
        idx: jax.Array,
        s_key: jax.Array,
    ) -> tuple[dict[str, jax.Array], dict[str, jax.Array] | None, optax.OptState, jax.Array]:
        bk = keys_arr[idx]
        bc = cue_arr[idx]
        bv = values_arr[idx]
        bt = target_arr[idx]
        loss, grads = jax.value_and_grad(_loss_fn)(p, e, bk, bc, bv, bt, s_key, arm)
        updates, o_state_new = optimizer.update(grads, o_state, p)
        p_new = optax.apply_updates(p, updates)
        if e is not None:
            e_new = predictive.update_target(e, p_new, decay=EMA_DECAY)
        else:
            e_new = None
        return p_new, e_new, o_state_new, loss

    losses = []
    for _ in range(int(steps)):
        batch_rng, bk = jax.random.split(batch_rng)
        sig_rng, sk = jax.random.split(sig_rng)
        idx = jax.random.randint(bk, (BATCH_SIZE,), 0, n)
        params, ema, opt_state, loss = step_fn(params, ema, opt_state, idx, sk)
        losses.append(loss)

    losses_arr = jnp.stack(losses) if losses else jnp.zeros((0,), dtype=jnp.float32)
    return params, ema, losses_arr
