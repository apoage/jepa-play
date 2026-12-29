"""J733-router-fit: Fit the 5-param router vector via action-only imitation.

Trains only the zero-initialized FP32 ``router`` weight vector (shape ``(5,)``)
on top of a frozen dual bundle augmented by ``route_memory.augment``.
Uses ``route_memory.step(..., arm=arm)`` inside ``jax.lax.scan`` over the
concatenation of the original early+late timing batch and the transformed
retain/revise pulse batch.

All sibling ``experiments.*`` imports are lazy for mock testing.
No CLI is provided for fitting.
"""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

EXPERIMENT_ID: str = "J733-router-fit"
TRAIN_SEEDS: Tuple[int, ...] = tuple(range(640000, 640128))
DEFAULT_SEED: int = 2902
ROUTER_SHAPE: Tuple[int, ...] = (5,)
ROUTER_KEY: str = "router"
TRAIN_ARMS: Tuple[str, ...] = ("learned", "constant")

EPOCHS: int = 4
BATCH_SIZE: int = 64
LEARNING_RATE: float = 0.01


def _get_route_memory() -> Any:
    from experiments import route_memory

    return route_memory


def _get_timing_batch() -> Any:
    from experiments import timing_batch

    return timing_batch


def _get_timing_fit() -> Any:
    from experiments import timing_fit

    return timing_fit


def _get_register_fit() -> Any:
    from experiments import register_fit

    return register_fit


def build_batch(
    seeds: Sequence[int] = TRAIN_SEEDS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build concatenated original (early+late) and transformed pulse batch.

    Returns ``(obs, actions, valid)`` with equal row counts from the original
    ``timing_batch.build`` output and ``register_fit.transform_timing_batch``.
    """
    tb = _get_timing_batch()
    tf = _get_timing_fit()
    rf = _get_register_fit()

    seed_tuple = tuple(int(s) for s in seeds)
    raw_batch = tb.build(seeds=seed_tuple)
    raw_obs, raw_act, raw_val = tf._validate_batch(raw_batch)
    pulse_obs, pulse_act, pulse_val = rf.transform_timing_batch(
        raw_obs, raw_act, raw_val, n_seeds=len(seed_tuple)
    )

    if raw_obs.shape[0] != pulse_obs.shape[0]:
        raise ValueError(
            f"Original batch rows {raw_obs.shape[0]} != pulse batch rows {pulse_obs.shape[0]}"
        )

    obs = np.concatenate([raw_obs, pulse_obs], axis=0)
    actions = np.concatenate([raw_act, pulse_act], axis=0)
    valid = np.concatenate([raw_val, pulse_val], axis=0)
    return obs, actions, valid


def _loss_fn(
    weights: jax.Array,
    bundle: Any,
    obs_b: jax.Array,
    act_b: jax.Array,
    val_b: jax.Array,
    *,
    arm: str,
    route_memory: Any,
) -> jax.Array:
    """Mean valid-token action cross-entropy via ``jax.lax.scan``."""
    aug_bundle = route_memory.augment(bundle, weights)
    h0 = jnp.asarray(aug_bundle["h0"], dtype=jnp.float32)
    batch_size = obs_b.shape[0]
    init_state = jnp.broadcast_to(h0[None, :], (batch_size,) + h0.shape)

    def _scan_body(state: jax.Array, obs_t: jax.Array) -> Tuple[jax.Array, jax.Array]:
        out = route_memory.step(aug_bundle, obs_t, state, arm=arm)
        return out.state, out.logits

    obs_t_major = jnp.swapaxes(obs_b, 0, 1)  # [T, B, D]
    _, logits_t_major = jax.lax.scan(_scan_body, init_state, obs_t_major)
    logits = jnp.swapaxes(logits_t_major, 0, 1)  # [B, T, A]

    ce = optax.softmax_cross_entropy_with_integer_labels(logits, act_b)
    mask = val_b.astype(jnp.float32)
    return jnp.sum(ce * mask) / jnp.maximum(jnp.sum(mask), 1.0)


@jax.default_matmul_precision("highest")
def fit(
    bundle: Any,
    obs: np.ndarray,
    actions: np.ndarray,
    valid: np.ndarray,
    *,
    arm: str,
    seed: int = DEFAULT_SEED,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
) -> Tuple[jax.Array, Dict[str, Any]]:
    """Optimize only the zero-initialized FP32 ``router`` vector ``(5,)``."""
    if arm not in TRAIN_ARMS:
        raise ValueError(f"Expected arm in {TRAIN_ARMS}, got {arm!r}")

    tf = _get_timing_fit()
    rm = _get_route_memory()
    obs_np, act_np, val_np = tf._validate_batch(
        {"obs": obs, "actions": actions, "valid": valid}
    )
    n_examples, seq_len = int(obs_np.shape[0]), int(obs_np.shape[1])

    weights = jnp.zeros(ROUTER_SHAPE, dtype=jnp.float32)
    optimizer = optax.adam(float(learning_rate))
    opt_state = optimizer.init(weights)

    @jax.jit
    def _update(
        w: jax.Array,
        o_state: optax.OptState,
        obs_b: jax.Array,
        act_b: jax.Array,
        val_b: jax.Array,
    ) -> Tuple[jax.Array, optax.OptState, jax.Array, jax.Array]:
        loss, grads = jax.value_and_grad(_loss_fn)(
            w, bundle, obs_b, act_b, val_b, arm=arm, route_memory=rm
        )
        grads_finite = jnp.all(jnp.isfinite(grads))
        updates, new_o_state = optimizer.update(grads, o_state, w)
        new_w = optax.apply_updates(w, updates)
        return new_w, new_o_state, loss, grads_finite

    rng = np.random.default_rng(seed=int(seed))
    epoch_losses = []
    total_steps = 0
    total_valid_tokens = 0

    for _ in range(int(epochs)):
        perm = rng.permutation(n_examples)
        loss_sum = 0.0
        valid_sum = 0
        for start in range(0, n_examples, int(batch_size)):
            idx = perm[start : start + int(batch_size)]
            obs_b = jnp.asarray(obs_np[idx], dtype=jnp.float32)
            act_b = jnp.asarray(act_np[idx], dtype=jnp.int32)
            val_b = jnp.asarray(val_np[idx], dtype=bool)
            weights, opt_state, loss, grads_finite = _update(
                weights, opt_state, obs_b, act_b, val_b
            )
            if not bool(grads_finite):
                raise FloatingPointError(
                    f"Non-finite gradients encountered at seed={seed}, arm={arm}, step={total_steps}"
                )
            n_val = int(val_np[idx].sum())
            loss_sum += float(loss) * n_val
            valid_sum += n_val
            total_steps += 1
        total_valid_tokens += valid_sum
        epoch_losses.append(loss_sum / max(valid_sum, 1))

    metrics: Dict[str, Any] = {
        "arm": str(arm),
        "seed": int(seed),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "n_examples": int(n_examples),
        "seq_len": int(seq_len),
        "total_steps": int(total_steps),
        "total_valid_tokens": int(total_valid_tokens),
        "epoch_losses": epoch_losses,
        "final_loss": float(epoch_losses[-1]) if epoch_losses else None,
        "router_shape": list(ROUTER_SHAPE),
        "router_norm": float(jnp.linalg.norm(weights)),
    }
    return weights, metrics
