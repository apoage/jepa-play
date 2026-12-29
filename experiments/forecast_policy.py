"""Direct policy readout from action-conditioned latent predictions (J853).

Replaces the hidden-state linear policy head [width, num_actions] of
`experiments.inspect_core` with a [OBS_DIM, num_actions] readout over the
per-action latent vectors predicted by `inspect_core._predict_latent`.
No skip connection from the hidden state `h` to action logits.

Arms:
- 'policy': masked CE on expert valid steps using predicted-latent logits only.
- 'jepa': adds action-conditioned latent MSE + SIGReg auxiliary from inspect_core.
- 'shuffled': same as 'jepa', but permutes actions across batch within each
  valid timestep for the auxiliary MSE target only (not for policy logits).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import optax

from experiments import inspect_core as ic
from jepa_play import predictive

WIDTH = ic.WIDTH  # 38
OBS_DIM = ic.OBS_DIM  # 32
NUM_ACTIONS = 6
EMA_DECAY = ic.EMA_DECAY
SIGREG_WEIGHT = ic.SIGREG_WEIGHT
BATCH_SIZE = ic.BATCH_SIZE
LR = ic.LR
ARMS = ic.ARMS


def init_params(
    key: jax.Array,
    width: int = WIDTH,
    *,
    num_actions: int = NUM_ACTIONS,
) -> dict[str, jax.Array]:
    """Initialize params via inspect_core with a [OBS_DIM, num_actions] policy head."""
    params = ic.init_params(key, width=width, num_actions=num_actions)
    k_pol = jax.random.fold_in(key, 1)
    params["policy_w"] = ic._glorot(k_pol, (OBS_DIM, num_actions), OBS_DIM, num_actions)
    return params


def count_params(params: dict[str, jax.Array]) -> int:
    """Return total scalar parameter count."""
    return ic.count_params(params)


def _unroll_hidden(
    params: dict[str, jax.Array],
    x: jax.Array,
    prev: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Run inspect_core._unroll using a dummy zero policy_w for unused logits."""
    width = params["gru_w_hh"].shape[0]
    num_actions = params["policy_b"].shape[0]
    compat = {**params, "policy_w": jnp.zeros((width, num_actions), dtype=jnp.float32)}
    h_seq, _unused_logits, enc_seq = ic._unroll(compat, x, prev)
    return h_seq, enc_seq


def logits(
    params: dict[str, jax.Array],
    h: jax.Array,
    swap: bool = False,
) -> jax.Array:
    """Compute action logits from per-action predicted latents.

    Supports arbitrary leading axes on `h` with trailing axis `width`.
    For each candidate action `a`, computes:
        inner_product(_predict_latent(params, h, a), policy_w[:, a]) + policy_b[a]
    When `swap=True`, rotates the candidate action axis by 1 before readout.
    """
    num_actions = params["policy_b"].shape[0]
    actions = jnp.arange(num_actions, dtype=jnp.int32)

    def pred_for_action(a: jax.Array) -> jax.Array:
        return ic._predict_latent(params, h, a)

    # Stack candidate predictions on axis -2: [..., num_actions, OBS_DIM]
    preds = jax.vmap(pred_for_action, in_axes=0, out_axes=-2)(actions)
    if swap:
        preds = jnp.roll(preds, shift=1, axis=-2)
    return jnp.einsum("...ad,da->...a", preds, params["policy_w"]) + params["policy_b"]


def step(
    params: dict[str, jax.Array],
    h: jax.Array,
    x: jax.Array,
    prev: jax.Array,
    *,
    swap: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Single causal recurrent step with forecast-only action logits."""
    prev_i = jnp.asarray(prev, dtype=jnp.int32)
    enc = predictive.encode(params, x) + params["prev_emb"][prev_i]
    h_new = predictive._gru_step(params, h, enc)
    return h_new, logits(params, h_new, swap=swap)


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
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm!r}; expected one of {ARMS}")

    h_exp, enc_exp = _unroll_hidden(params, exp_batch["x"], exp_batch["prev"])
    logits_exp = logits(params, h_exp)
    ce = ic._masked_ce(logits_exp, exp_batch["actions"], exp_batch["mask"])

    if arm == "policy":
        return ce

    h_int, enc_int = _unroll_hidden(params, int_batch["x"], int_batch["prev"])
    k_shuf_exp, k_shuf_int, k_reg = jax.random.split(key, 3)

    a_exp = exp_batch["actions"]
    a_int = int_batch["actions"]
    if arm == "shuffled":
        a_exp = ic._shuffle_valid_per_step(a_exp, exp_batch["predict_mask"], k_shuf_exp)
        a_int = ic._shuffle_valid_per_step(a_int, int_batch["predict_mask"], k_shuf_int)

    pred_exp = ic._predict_latent(params, h_exp, a_exp)
    tgt_exp = jax.lax.stop_gradient(predictive.encode(ema, exp_batch["future"]))
    pred_int = ic._predict_latent(params, h_int, a_int)
    tgt_int = jax.lax.stop_gradient(predictive.encode(ema, int_batch["future"]))

    pred_all = jnp.concatenate([pred_exp, pred_int], axis=0)
    tgt_all = jnp.concatenate([tgt_exp, tgt_int], axis=0)
    pmask_all = jnp.concatenate([exp_batch["predict_mask"], int_batch["predict_mask"]], axis=0)
    mse = ic._masked_mse(pred_all, tgt_all, pmask_all)

    enc_all = jnp.concatenate([enc_exp, enc_int], axis=0)
    vmask_all = jnp.concatenate([exp_batch["mask"], int_batch["predict_mask"]], axis=0)
    reg = ic._masked_sigreg(enc_all, vmask_all, k_reg)

    return ce + mse + SIGREG_WEIGHT * reg


def fit(
    expert: dict,
    intervention: dict,
    seed: int,
    arm: str,
    *,
    steps: int = 500,
    batch_size: int = BATCH_SIZE,
    lr: float = LR,
    num_actions: int = NUM_ACTIONS,
    width: int = WIDTH,
) -> tuple[dict[str, jax.Array], dict[str, jax.Array], jax.Array]:
    """Train the forecast-policy core on paired expert and intervention traces."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm!r}; expected one of {ARMS}")

    exp = ic._to_jax_trace(expert)
    intv = ic._to_jax_trace(intervention)
    n_worlds = exp["x"].shape[0]

    key = jax.random.PRNGKey(int(seed))
    k_init, k_loop = jax.random.split(key)
    params = init_params(k_init, width=width, num_actions=num_actions)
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
    (params, ema, _), losses = jax.lax.scan(train_step, (params, ema, opt_state), step_keys)
    return params, ema, losses
