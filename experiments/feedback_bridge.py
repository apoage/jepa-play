"""J687-feedback-bridge: Trained 7x33 bridge with recurrent hidden-state feedback write.

Extends the frozen J678 wide compact controller (width-38 augmented predictor,
state width 71) with a predictive feedback write into the first 32 hidden
values AFTER computing logits:

    delta = pred_feat @ bridge.T
    logits = frozen_logits + delta
    A = concat([base['wa'], base['read_w'].reshape(1, 32)], axis=0)
    next_h = clip(next_state[..., :32] + tanh(delta) @ (A / max(||A||_F, 1e-6)), -1, 1)
    next_state = concat([next_h, next_state[..., 32:]], axis=-1)

Only the zero-initialized ``(7, 33)`` FP32 ``bridge`` matrix is learned. During
training, gradients flow through the recurrent state writes via ``jax.lax.scan``
with no cached rollouts.

Three eval arms are supported against the same frozen bundle:
  - ``feedback``: ``experiments.feedback_bridge.step`` with learned feedback matrix.
  - ``cut``:      ``visible_bridge.step(..., arm="prediction")`` with the same feedback matrix.
  - ``readout``:  ``visible_bridge.step(..., arm="prediction")`` with J684 prediction matrix.

CLI (fit):
    python -m experiments.feedback_bridge \\
        --base DIR --predictive DIR --fit DIR --compact DIR --trained DIR --out NEW_DIR

CLI (eval):
    python -m experiments.feedback_rollout \\
        --base DIR --predictive DIR --fit DIR --compact DIR --trained DIR \\
        --bridge J684_OUT --feedback J687_OUT --out NEW_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments import visible_bridge as vb
from jepa_play import recurrent

EXPERIMENT_ID: str = "J687-feedback-bridge"
FAMILY: str = vb.FAMILY
COMPACT_SOURCE: str = vb.COMPACT_SOURCE
COMPACT_STATE_SIZE: int = vb.COMPACT_STATE_SIZE
BASE_DIM: int = vb.BASE_DIM
BRIDGE_SHAPE: Tuple[int, int] = vb.BRIDGE_SHAPE
BRIDGE_KEY: str = vb.BRIDGE_KEY
EXPECTED_POLICIES: Tuple[str, ...] = vb.EXPECTED_POLICIES
TRAIN_SEEDS: Tuple[int, ...] = vb.TRAIN_SEEDS
EPOCHS: int = vb.EPOCHS
BATCH_SIZE: int = vb.BATCH_SIZE
LEARNING_RATE: float = vb.LEARNING_RATE

FIT_DIRNAME: str = "feedback"


def _action_projection(base: Mapping[str, Any]) -> jax.Array:
    """Build Frobenius-normalized action-order projection ``A`` of shape ``(7, 32)``."""
    wa = jnp.asarray(base["wa"], dtype=jnp.float32)
    read_w = jnp.asarray(base["read_w"], dtype=jnp.float32).reshape(1, BASE_DIM)
    proj = jnp.concatenate([wa, read_w], axis=0)
    norm = jnp.maximum(jnp.linalg.norm(proj, ord="fro"), 1e-6)
    return proj / norm


def _step_core(
    bundle: Mapping[str, Any],
    obs_2d: jax.Array,
    st_2d: jax.Array,
    bridge: jax.Array,
) -> Tuple[jax.Array, jax.Array]:
    """Compute ``(post_write_state_2d, logits_2d)`` for a single batched step."""
    next_state_2d, frozen_logits, _state_feat, pred_feat = vb._step_features(
        bundle, obs_2d, st_2d
    )
    delta = pred_feat @ bridge.T
    logits_2d = frozen_logits + delta

    proj = _action_projection(bundle["base"])
    next_h = jnp.clip(
        next_state_2d[..., :BASE_DIM] + jnp.tanh(delta) @ proj,
        -1.0,
        1.0,
    )
    post_write_state_2d = jnp.concatenate([next_h, next_state_2d[..., BASE_DIM:]], axis=-1)
    return post_write_state_2d, logits_2d


def step(
    bundle: Mapping[str, Any],
    observation: jax.Array,
    state: jax.Array,
) -> recurrent.StepOutput:
    """Single streaming step with predictive feedback write into ``state[..., :32]``."""
    obs = jnp.asarray(observation, dtype=jnp.float32)
    st = jnp.asarray(state, dtype=jnp.float32)
    is_scalar = obs.ndim == 1
    if is_scalar:
        obs_2d = obs[None, :]
        st_2d = st[None, :]
    elif obs.ndim == 2:
        obs_2d = obs
        st_2d = st
    else:
        raise ValueError(
            f"Expected observation ndim 1 or 2, got shape {tuple(obs.shape)}"
        )

    bridge = jnp.asarray(bundle[BRIDGE_KEY], dtype=jnp.float32)
    if bridge.shape != BRIDGE_SHAPE:
        raise ValueError(
            f"Expected bridge shape {BRIDGE_SHAPE}, got {tuple(bridge.shape)}"
        )

    next_state_2d, logits_2d = _step_core(bundle, obs_2d, st_2d, bridge)

    if is_scalar:
        next_state = next_state_2d[0]
        logits = logits_2d[0]
    else:
        next_state = next_state_2d
        logits = logits_2d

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


def rollout_logits(
    bundle: Mapping[str, Any],
    bridge: jax.Array,
    obs_btc: jax.Array,
) -> jax.Array:
    """Unroll ``_step_core`` over ``obs_btc`` via ``jax.lax.scan`` (no cached rollouts)."""
    batch_size = obs_btc.shape[0]
    h0 = jnp.asarray(bundle["h0"], dtype=jnp.float32)
    init_state = jnp.broadcast_to(h0[None, :], (batch_size, h0.shape[0]))
    obs_tbc = jnp.swapaxes(obs_btc, 0, 1)

    def _scan_step(state: jax.Array, obs_t: jax.Array) -> Tuple[jax.Array, jax.Array]:
        next_state, logits = _step_core(bundle, obs_t, state, bridge)
        return next_state, logits

    _, logits_tbc = jax.lax.scan(_scan_step, init_state, obs_tbc)
    return jnp.swapaxes(logits_tbc, 0, 1)


def fit_feedback_bridge(
    bundle: Mapping[str, Any],
    obs_np: np.ndarray,
    actions_np: np.ndarray,
    valid_np: np.ndarray,
    *,
    fit_seed: int,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
) -> Tuple[jax.Array, Dict[str, Any]]:
    """Optimize only the zero-initialized ``(7, 33)`` FP32 ``bridge`` matrix via scan."""
    n_examples, seq_len, _ = obs_np.shape
    bridge = jnp.zeros(BRIDGE_SHAPE, dtype=jnp.float32)
    optimizer = optax.adam(learning_rate=learning_rate)
    opt_state = optimizer.init(bridge)

    def _loss_fn(
        w: jax.Array,
        obs_b: jax.Array,
        act_b: jax.Array,
        valid_b: jax.Array,
    ) -> jax.Array:
        logits = rollout_logits(bundle, w, obs_b)
        token_ce = optax.softmax_cross_entropy_with_integer_labels(logits, act_b)
        mask = valid_b.astype(jnp.float32)
        denom = jnp.maximum(jnp.sum(mask), 1.0)
        return jnp.sum(token_ce * mask) / denom

    @jax.jit
    def _update(
        w: jax.Array,
        o_state: optax.OptState,
        obs_b: jax.Array,
        act_b: jax.Array,
        valid_b: jax.Array,
    ) -> Tuple[jax.Array, optax.OptState, jax.Array]:
        loss, grad = jax.value_and_grad(_loss_fn)(w, obs_b, act_b, valid_b)
        updates, new_o_state = optimizer.update(grad, o_state, w)
        new_w = optax.apply_updates(w, updates)
        return new_w, new_o_state, loss

    rng = np.random.default_rng(10000 + int(fit_seed))
    epoch_losses: list[float] = []
    total_steps = 0
    total_valid_tokens = 0

    with jax.default_matmul_precision("highest"):
        for _epoch in range(int(epochs)):
            perm = rng.permutation(n_examples)
            loss_sum = 0.0
            valid_sum = 0
            for start in range(0, n_examples, int(batch_size)):
                idx = perm[start : start + int(batch_size)]
                obs_b = jnp.asarray(obs_np[idx], dtype=jnp.float32)
                act_b = jnp.asarray(actions_np[idx], dtype=jnp.int32)
                val_b = jnp.asarray(valid_np[idx], dtype=bool)
                bridge, opt_state, loss = _update(
                    bridge, opt_state, obs_b, act_b, val_b
                )
                n_val = int(valid_np[idx].sum())
                loss_sum += float(loss) * n_val
                valid_sum += n_val
                total_steps += 1
            total_valid_tokens += valid_sum
            epoch_losses.append(loss_sum / max(valid_sum, 1))

    if not np.isfinite(epoch_losses).all() or not np.isfinite(np.asarray(bridge)).all():
        raise FloatingPointError("Nonfinite predictive feedback fit")
    metrics: Dict[str, Any] = {
        "fit_seed": int(fit_seed),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "n_examples": int(n_examples),
        "seq_len": int(seq_len),
        "total_steps": int(total_steps),
        "total_valid_tokens": int(total_valid_tokens),
        "epoch_losses": epoch_losses,
        "final_loss": float(epoch_losses[-1]) if epoch_losses else None,
        "bridge_shape": list(BRIDGE_SHAPE),
    }
    return bridge, metrics


def run_fit(
    base_dir: Path | str,
    predictive_dir: Path | str,
    fit_dir: Path | str,
    compact_dir: Path | str,
    trained_dir: Path | str,
    *,
    out_dir: Path | str,
    expected_names: Sequence[str] = EXPECTED_POLICIES,
    seeds: Sequence[int] = TRAIN_SEEDS,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    compact_source: str = COMPACT_SOURCE,
    expected_h0_size: int = COMPACT_STATE_SIZE,
) -> Dict[str, Any]:
    """Fit ``feedback`` 7x33 bridges for all expected policies."""
    out_path = Path(out_dir)
    vb._refuse_overwrite(out_path)

    tb = vb._get_timing_batch()
    tf = vb._get_timing_fit()
    batch = tb.build(seeds=tuple(int(s) for s in seeds))
    obs_np, act_np, valid_np = tf._validate_batch(batch)

    out_path.mkdir(parents=True, exist_ok=True)
    fit_out_dir = out_path / FIT_DIRNAME
    fit_out_dir.mkdir(parents=True, exist_ok=True)

    policies_summary: Dict[str, Any] = {}
    saved_paths: Dict[str, str] = {}
    compact_h0_sizes: Dict[str, int] = {}

    for name in expected_names:
        name_str = str(name)
        fit_seed = tf._fit_seed_from_name(name_str)
        bundle = vb.load_bundle(
            base_dir,
            predictive_dir,
            fit_dir,
            compact_dir,
            trained_dir,
            name_str,
            compact_source=compact_source,
            expected_h0_size=expected_h0_size,
        )
        compact_h0_sizes[name_str] = int(bundle["h0"].shape[0])
        bridge, metrics = fit_feedback_bridge(
            bundle,
            obs_np,
            act_np,
            valid_np,
            fit_seed=fit_seed,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
        )
        metrics["arm"] = FIT_DIRNAME
        metrics["compact_source"] = compact_source
        metrics["compact_h0_size"] = compact_h0_sizes[name_str]
        metrics["n_seeds"] = len(seeds)
        npz_path = fit_out_dir / f"{name_str}.npz"
        vb._save_bridge_npz(npz_path, bridge)
        policies_summary[name_str] = metrics
        saved_paths[name_str] = str(npz_path)

    summary: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "family": FAMILY,
        "compact_source": compact_source,
        "expected_h0_size": int(expected_h0_size),
        "compact_h0_sizes": compact_h0_sizes,
        "bridge_shape": list(BRIDGE_SHAPE),
        "n_seeds": len(seeds),
        "seed_start": int(seeds[0]) if seeds else None,
        "seed_end": int(seeds[-1]) if seeds else None,
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "policies": policies_summary,
        "paths": saved_paths,
    }
    metrics_path = out_path / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.feedback_bridge",
        description=f"{EXPERIMENT_ID} trained 7x33 feedback-write JEPA bridge.",
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--predictive", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    result = run_fit(
        args.base,
        args.predictive,
        args.fit,
        args.compact,
        args.trained,
        out_dir=args.out,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
