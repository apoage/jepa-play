"""Causal recurrent GRU core with action-conditioned latent auxiliary (J780).

Arms:
- 'jepa': masked CE on expert valid steps + MSE latent forecast on expert and
  intervention valid nonterminal transitions + 0.1 * SIGReg on online valid
  observations (32 directions, uniform sampling over valid rows, no zero padding).
- 'policy': masked CE on expert valid steps only (identical parameter layout
  and minibatch streams; auxiliary head receives no gradient).
- 'shuffled': same as 'jepa', but auxiliary action inputs are randomly permuted
  across the batch within each timestep restricted to valid rows.

Reuses encoder + GRU initialization and EMA helpers from jepa_play.predictive.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import optax

from jepa_play import predictive
from jepa_play.sigreg import sigreg

WIDTH = 38
OBS_DIM = predictive.OBS_DIM  # 32
NUM_ACTIONS = 4
NUM_PREV = 5  # 0..3 executed actions, 4 = start
EMA_DECAY = 0.99
SIGREG_WEIGHT = 0.1
SIGREG_DIRECTIONS = 32
BATCH_SIZE = 64
LR = 1e-3
ARMS = ("jepa", "policy", "shuffled")

CORE_KEYS = predictive.ENCODER_KEYS + predictive.GRU_KEYS
POLICY_KEYS = ("prev_emb", "policy_w", "policy_b")
AUX_KEYS = ("aux_cmd_emb", "aux_w", "aux_b")


def _glorot(key: jax.Array, shape: tuple[int, ...], fan_in: int, fan_out: int) -> jax.Array:
    limit = jnp.sqrt(6.0 / float(fan_in + fan_out))
    return jax.random.uniform(key, shape, minval=-limit, maxval=limit, dtype=jnp.float32)


def init_params(key: jax.Array, width: int = WIDTH, *, num_actions: int = NUM_ACTIONS) -> dict[str, jax.Array]:
    """Initialize flat parameter dictionary reusing predictive encoder + GRU."""
    k_pred, k_prev, k_pol, k_aux_emb, k_aux_w = jax.random.split(key, 5)
    base = predictive.init(k_pred, width=width)
    params = {k: base[k] for k in CORE_KEYS}
    params["prev_emb"] = _glorot(k_prev, (num_actions + 1, OBS_DIM), num_actions + 1, OBS_DIM)
    params["policy_w"] = _glorot(k_pol, (width, num_actions), width, num_actions)
    params["policy_b"] = jnp.zeros((num_actions,), dtype=jnp.float32)
    params["aux_cmd_emb"] = _glorot(k_aux_emb, (num_actions, width), num_actions, width)
    params["aux_w"] = _glorot(k_aux_w, (width, OBS_DIM), width, OBS_DIM)
    params["aux_b"] = jnp.zeros((OBS_DIM,), dtype=jnp.float32)
    return params


def count_params(params: dict[str, jax.Array]) -> int:
    """Return total scalar parameter count."""
    return int(sum(v.size for v in params.values()))


def step(
    params: dict[str, jax.Array],
    h: jax.Array,
    x: jax.Array,
    prev: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Single causal recurrent step.

    Args:
        params: model parameter dictionary.
        h: previous hidden state [N, WIDTH] float32 (zeros at start).
        x: current observation [N, 32] float32.
        prev: previous executed command int [N], num_actions for start, otherwise previous action index.

    Returns:
        (h_new [N, WIDTH], logits [N, num_actions]).
    """
    prev_i = jnp.asarray(prev, dtype=jnp.int32)
    enc = predictive.encode(params, x) + params["prev_emb"][prev_i]
    h_new = predictive._gru_step(params, h, enc)
    logits = h_new @ params["policy_w"] + params["policy_b"]
    return h_new, logits


def _unroll(
    params: dict[str, jax.Array],
    x: jax.Array,
    prev: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Unroll causal GRU over [N, T, 32].

    Returns:
        h_seq: [N, T, WIDTH] post-step hidden states.
        logits: [N, T, 4] action logits.
        enc_seq: [N, T, 32] online observation encodings (without prev_emb).
    """
    n, _t, _ = x.shape
    width = params["gru_w_hh"].shape[0]
    enc_seq = predictive.encode(params, x)
    prev_i = jnp.asarray(prev, dtype=jnp.int32)
    inp_seq = enc_seq + params["prev_emb"][prev_i]
    h0 = jnp.zeros((n, width), dtype=jnp.float32)

    def body(h: jax.Array, inp_t: jax.Array) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        h_new = predictive._gru_step(params, h, inp_t)
        logits_t = h_new @ params["policy_w"] + params["policy_b"]
        return h_new, (h_new, logits_t)

    _, (h_seq, logits) = jax.lax.scan(
        body,
        h0,
        jnp.swapaxes(inp_seq, 0, 1),
    )
    return jnp.swapaxes(h_seq, 0, 1), jnp.swapaxes(logits, 0, 1), enc_seq


def _predict_latent(
    params: dict[str, jax.Array],
    h_seq: jax.Array,
    actions: jax.Array,
) -> jax.Array:
    """Predict next latent [N, T, 32] from tanh(h + cmd_emb[action])."""
    a = jnp.asarray(actions, dtype=jnp.int32)
    z = jnp.tanh(h_seq + params["aux_cmd_emb"][a])
    return z @ params["aux_w"] + params["aux_b"]


def _shuffle_valid_per_step(
    actions: jax.Array,
    valid: jax.Array,
    key: jax.Array,
) -> jax.Array:
    """Permute actions across batch within each timestep among valid rows only."""
    b, t = actions.shape
    keys = jax.random.split(key, t)

    def permute_col(a_col: jax.Array, m_col: jax.Array, k: jax.Array) -> jax.Array:
        u = jax.random.uniform(k, (b,))
        perm = jnp.argsort(jnp.where(m_col, u, 2.0))
        order = jnp.argsort(jnp.where(m_col, 0.0, 1.0), stable=True)
        out = a_col.at[order].set(jnp.where(m_col[order], a_col[perm], a_col[order]))
        return out

    shuffled = jax.vmap(permute_col, in_axes=(1, 1, 0), out_axes=1)(actions, valid, keys)
    return shuffled


def _masked_ce(logits: jax.Array, actions: jax.Array, mask: jax.Array) -> jax.Array:
    m = jnp.asarray(mask, dtype=jnp.float32)
    per_step = optax.softmax_cross_entropy_with_integer_labels(logits, jnp.asarray(actions, dtype=jnp.int32))
    return jnp.sum(per_step * m) / jnp.maximum(jnp.sum(m), 1.0)


def _masked_mse(pred: jax.Array, target: jax.Array, mask: jax.Array) -> jax.Array:
    m = jnp.asarray(mask, dtype=jnp.float32)
    per_step = jnp.mean((pred - target) ** 2, axis=-1)
    return jnp.sum(per_step * m) / jnp.maximum(jnp.sum(m), 1.0)


def _masked_sigreg(enc: jax.Array, mask: jax.Array, key: jax.Array) -> jax.Array:
    """Uniformly sample valid encoded rows (no zero padding) and compute SIGReg."""
    k_samp, k_dir = jax.random.split(key)
    flat_enc = enc.reshape(-1, enc.shape[-1])
    flat_mask = jnp.asarray(mask, dtype=jnp.bool_).reshape(-1)
    n_sample = flat_enc.shape[0]
    valid = jnp.nonzero(flat_mask, size=n_sample)[0]
    idx = valid[jax.random.randint(k_samp, (n_sample,), 0, flat_mask.sum())]
    sampled = flat_enc[idx]
    return sigreg(sampled, k_dir, directions=SIGREG_DIRECTIONS)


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

    h_exp, logits_exp, enc_exp = _unroll(params, exp_batch["x"], exp_batch["prev"])
    ce = _masked_ce(logits_exp, exp_batch["actions"], exp_batch["mask"])

    if arm == "policy":
        return ce

    h_int, _logits_int, enc_int = _unroll(params, int_batch["x"], int_batch["prev"])
    k_shuf_exp, k_shuf_int, k_reg = jax.random.split(key, 3)

    a_exp = exp_batch["actions"]
    a_int = int_batch["actions"]
    if arm == "shuffled":
        a_exp = _shuffle_valid_per_step(a_exp, exp_batch["predict_mask"], k_shuf_exp)
        a_int = _shuffle_valid_per_step(a_int, int_batch["predict_mask"], k_shuf_int)

    pred_exp = _predict_latent(params, h_exp, a_exp)
    tgt_exp = jax.lax.stop_gradient(predictive.encode(ema, exp_batch["future"]))
    pred_int = _predict_latent(params, h_int, a_int)
    tgt_int = jax.lax.stop_gradient(predictive.encode(ema, int_batch["future"]))

    pred_all = jnp.concatenate([pred_exp, pred_int], axis=0)
    tgt_all = jnp.concatenate([tgt_exp, tgt_int], axis=0)
    pmask_all = jnp.concatenate([exp_batch["predict_mask"], int_batch["predict_mask"]], axis=0)
    mse = _masked_mse(pred_all, tgt_all, pmask_all)

    enc_all = jnp.concatenate([enc_exp, enc_int], axis=0)
    # Intervention has no imitation labels. Include its valid transition inputs.
    vmask_all = jnp.concatenate([exp_batch["mask"], int_batch["predict_mask"]], axis=0)
    reg = _masked_sigreg(enc_all, vmask_all, k_reg)

    return ce + mse + SIGREG_WEIGHT * reg


def _to_jax_trace(trace: dict) -> dict[str, jax.Array]:
    return {
        "x": jnp.asarray(trace["x"], dtype=jnp.float32),
        "prev": jnp.asarray(trace["prev"], dtype=jnp.int32),
        "actions": jnp.asarray(trace["actions"], dtype=jnp.int32),
        "mask": jnp.asarray(trace["mask"], dtype=jnp.bool_),
        "future": jnp.asarray(trace["future"], dtype=jnp.float32),
        "predict_mask": jnp.asarray(trace["predict_mask"], dtype=jnp.bool_),
    }


def fit(
    expert: dict,
    intervention: dict,
    seed: int,
    arm: str,
    steps: int = 2000,
    batch_size: int = BATCH_SIZE,
    lr: float = LR,
    *,
    num_actions: int = NUM_ACTIONS,
    width: int = WIDTH,
) -> tuple[dict[str, jax.Array], dict[str, jax.Array], jax.Array]:
    """Train the causal GRU core on paired expert and intervention traces.

    Uses identical parameter initialization and minibatch index streams across
    all arms. Returns (params, ema, losses[steps]).
    """
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm!r}; expected one of {ARMS}")

    exp = _to_jax_trace(expert)
    intv = _to_jax_trace(intervention)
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
