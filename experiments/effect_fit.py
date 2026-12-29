"""Action-effect and reveal-probability auxiliary fit for J793 (#158).

Reuses the five-action causal GRU core from ``experiments.inspect_core`` and
the missing-observation environment constants from ``experiments.inspect_missing``.

Arms:
- 'policy', 'shuffled', 'jepa': delegated unchanged to
  ``inspect_core.fit(..., num_actions=5)``.
- 'effect': same params, optimizer, minibatches, CE, SIGReg, and EMA schedule
  as 'jepa', but predicts stopped EMA-encoded observable effects with
  unpredictable fields removed:
    * ADVANCE: all zeros (unknown next key and sign removed).
    * INSPECT: current observation product with sign set to zero.
  The first auxiliary output coordinate (index 0) is reserved as the reveal
  logit for a masked BCE loss against the observed nonzero future sign
  indicator on valid nonterminal INSPECT transitions; coordinates 1..OBS_DIM-1
  receive the masked latent MSE.
- 'scrambled': identical to 'effect' except the auxiliary action INPUT is
  randomly permuted across valid batch rows within each timestep (as in
  ``inspect_core`` 'shuffled').
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import optax

from experiments import inspect_core, inspect_missing
from jepa_play import predictive

NUM_ACTIONS = 5
ADVANCE = inspect_missing.ADVANCE
INSPECT = inspect_missing.INSPECT
WIDTH = inspect_core.WIDTH
OBS_DIM = inspect_core.OBS_DIM
BATCH_SIZE = inspect_core.BATCH_SIZE
LR = inspect_core.LR
EMA_DECAY = inspect_core.EMA_DECAY
SIGREG_WEIGHT = inspect_core.SIGREG_WEIGHT

DELEGATE_ARMS = inspect_core.ARMS
EFFECT_ARMS = ("effect", "scrambled")
ARMS = DELEGATE_ARMS + EFFECT_ARMS


def effect_observation(x: jax.Array, actions: jax.Array) -> jax.Array:
    """Build observable effect target input with unpredictable fields removed.

    - ADVANCE: all zeros (unknown next key and sign zeroed).
    - INSPECT: same current product ``x[..., :-1]`` with sign ``x[..., -1]`` zeroed.
    - Other actions (terminal in inspect_missing): all zeros.
    """
    x_f = jnp.asarray(x, dtype=jnp.float32)
    a = jnp.asarray(actions, dtype=jnp.int32)
    x_no_sign = x_f.at[..., -1].set(0.0)
    is_inspect = (a == INSPECT)[..., None]
    return jnp.where(is_inspect, x_no_sign, jnp.zeros_like(x_f))


def _masked_bce(logits: jax.Array, targets: jax.Array, mask: jax.Array) -> jax.Array:
    m = jnp.asarray(mask, dtype=jnp.float32)
    per_step = optax.sigmoid_binary_cross_entropy(
        logits, jnp.asarray(targets, dtype=jnp.float32)
    )
    return jnp.sum(per_step * m) / jnp.maximum(jnp.sum(m), 1.0)


def compute_loss(
    params: dict[str, jax.Array],
    ema: dict[str, jax.Array],
    exp_batch: dict[str, jax.Array],
    int_batch: dict[str, jax.Array],
    key: jax.Array,
    *,
    arm: str,
) -> jax.Array:
    """Compute scalar loss for the given arm."""
    if arm in DELEGATE_ARMS:
        return inspect_core.compute_loss(params, ema, exp_batch, int_batch, key, arm=arm)
    if arm not in EFFECT_ARMS:
        raise ValueError(f"Unknown arm: {arm!r}; expected one of {ARMS}")

    h_exp, logits_exp, enc_exp = inspect_core._unroll(
        params, exp_batch["x"], exp_batch["prev"]
    )
    ce = inspect_core._masked_ce(logits_exp, exp_batch["actions"], exp_batch["mask"])

    h_int, _logits_int, enc_int = inspect_core._unroll(
        params, int_batch["x"], int_batch["prev"]
    )
    k_shuf_exp, k_shuf_int, k_reg = jax.random.split(key, 3)

    a_exp = exp_batch["actions"]
    a_int = int_batch["actions"]
    a_exp_in = a_exp
    a_int_in = a_int
    if arm == "scrambled":
        a_exp_in = inspect_core._shuffle_valid_per_step(
            a_exp, exp_batch["predict_mask"], k_shuf_exp
        )
        a_int_in = inspect_core._shuffle_valid_per_step(
            a_int, int_batch["predict_mask"], k_shuf_int
        )

    pred_exp = inspect_core._predict_latent(params, h_exp, a_exp_in)
    eff_exp = effect_observation(exp_batch["x"], a_exp)
    tgt_exp = jax.lax.stop_gradient(predictive.encode(ema, eff_exp))

    pred_int = inspect_core._predict_latent(params, h_int, a_int_in)
    eff_int = effect_observation(int_batch["x"], a_int)
    tgt_int = jax.lax.stop_gradient(predictive.encode(ema, eff_int))

    pred_all = jnp.concatenate([pred_exp, pred_int], axis=0)
    tgt_all = jnp.concatenate([tgt_exp, tgt_int], axis=0)
    pmask_all = jnp.concatenate(
        [exp_batch["predict_mask"], int_batch["predict_mask"]], axis=0
    )

    # Coordinate 0 is reserved for the INSPECT reveal logit; 1..OBS_DIM-1 get latent MSE.
    mse = inspect_core._masked_mse(pred_all[..., 1:], tgt_all[..., 1:], pmask_all)

    rev_tgt_all = jnp.concatenate(
        [
            (exp_batch["future"][..., -1] != 0.0).astype(jnp.float32),
            (int_batch["future"][..., -1] != 0.0).astype(jnp.float32),
        ],
        axis=0,
    )
    act_all = jnp.concatenate([a_exp, a_int], axis=0)
    rev_mask_all = pmask_all & (act_all == INSPECT)
    bce = _masked_bce(pred_all[..., 0], rev_tgt_all, rev_mask_all)

    enc_all = jnp.concatenate([enc_exp, enc_int], axis=0)
    vmask_all = jnp.concatenate(
        [exp_batch["mask"], int_batch["predict_mask"]], axis=0
    )
    reg = inspect_core._masked_sigreg(enc_all, vmask_all, k_reg)

    return ce + mse + bce + SIGREG_WEIGHT * reg


def fit(
    expert: dict,
    intervention: dict,
    seed: int,
    arm: str,
    steps: int = 500,
    batch_size: int = BATCH_SIZE,
    lr: float = LR,
    *,
    num_actions: int = NUM_ACTIONS,
) -> tuple[dict[str, jax.Array], dict[str, jax.Array], jax.Array]:
    """Train the five-action causal GRU core.

    Arms 'policy', 'shuffled', and 'jepa' delegate unchanged to
    ``inspect_core.fit(..., num_actions=num_actions)``.
    Arms 'effect' and 'scrambled' reuse the exact same initialization,
    optimizer, minibatch streams, and EMA schedule.
    """
    if arm in DELEGATE_ARMS:
        return inspect_core.fit(
            expert,
            intervention,
            seed,
            arm,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            num_actions=num_actions,
        )
    if arm not in EFFECT_ARMS:
        raise ValueError(f"Unknown arm: {arm!r}; expected one of {ARMS}")

    exp = inspect_core._to_jax_trace(expert)
    intv = inspect_core._to_jax_trace(intervention)
    n_worlds = exp["x"].shape[0]

    key = jax.random.PRNGKey(int(seed))
    k_init, k_loop = jax.random.split(key)
    params = inspect_core.init_params(k_init, width=WIDTH, num_actions=num_actions)
    ema = predictive.initial_target(params)

    opt = optax.adam(lr)
    opt_state = opt.init(params)

    def loss_fn(p, e, eb, ib, lk):
        return compute_loss(p, e, eb, ib, lk, arm=arm)

    grad_fn = jax.value_and_grad(loss_fn)

    def train_step(carry, step_key):
        p, e, os = carry
        k_batch, k_loss = jax.random.split(step_key)
        idx = jax.random.randint(k_batch, (batch_size,), 0, n_worlds)
        eb = {k: v[idx] for k, v in exp.items()}
        ib = {k: v[idx] for k, v in intv.items()}
        loss_val, grads = grad_fn(p, e, eb, ib, k_loss)
        updates, os_new = opt.update(grads, os, p)
        p_new = optax.apply_updates(p, updates)
        e_new = predictive.update_target(e, p_new, decay=EMA_DECAY)
        return (p_new, e_new, os_new), loss_val

    step_keys = jax.random.split(k_loop, int(steps))
    (params, ema, _), losses = jax.lax.scan(
        train_step, (params, ema, opt_state), step_keys
    )
    return params, ema, losses
