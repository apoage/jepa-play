"""J684-visible-bridge: Trained 7x33 bridge from live JEPA prediction on visible goals.

Gives the frozen J678 wide compact controller (width-38 augmented predictor,
state width 71) access to its JEPA prediction when goals remain visible across
consecutive ticks (``prev_visible == 1``), where J621's ``prev_visible`` gate
normally zeros the predictive correction.

Arms supported by ``step``:
  - ``zero``:       frozen J678 wide policy, zero bridge residual.
  - ``state``:      residual ``bridge @ (prev_visible * norm(goal) * [next_base, 1])``.
  - ``prediction``: residual ``bridge @ (prev_visible * existing_feat)``.

Every step calls ``live_predictor.features`` exactly once. No new state is
added; erasing ``bridge`` restores the frozen policy exactly.

During fitting, frozen ``base_logits + vis_feat @ read_map.T`` and both bridge
feature vectors are precomputed by batched ``jax.lax.scan`` over the J640
demonstrations (``640000..640127``), and only the zero-initialized ``(7, 33)``
FP32 ``bridge`` matrix is optimized for 2 epochs with batch size 64 and Adam
(``lr=3e-4``) using identical permutation order per fit.

All sibling ``experiments.*`` imports are lazy for mock testing.

CLI:
    python -m experiments.visible_bridge \\
        --base DIR --predictive DIR --fit DIR --compact DIR --trained DIR --out NEW_DIR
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

from jepa_play import recurrent

EXPERIMENT_ID: str = "J684-visible-bridge"
FAMILY: str = "visibility"
COMPACT_SOURCE: str = "augmented"
COMPACT_STATE_SIZE: int = 71
BASE_DIM: int = 32
OBS_DIM: int = 32
BRIDGE_SHAPE: Tuple[int, int] = (7, 33)
VALID_ARMS: Tuple[str, ...] = ("zero", "state", "prediction")
FIT_ARMS: Tuple[str, ...] = ("state", "prediction")

EXPECTED_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)
TRAIN_SEEDS: Tuple[int, ...] = tuple(range(640000, 640128))
EPOCHS: int = 2
BATCH_SIZE: int = 64
LEARNING_RATE: float = 3e-4
BRIDGE_KEY: str = "bridge"


def _get_live_predictor() -> Any:
    from experiments import live_predictor

    return live_predictor


def _get_joint_goal_memory() -> Any:
    from experiments import joint_goal_memory

    return joint_goal_memory


def _get_compact_live() -> Any:
    from experiments import compact_live

    return compact_live


def _get_predictive_eval() -> Any:
    from experiments import predictive_eval

    return predictive_eval


def _get_timing_eval() -> Any:
    from experiments import timing_eval

    return timing_eval


def _get_timing_batch() -> Any:
    from experiments import timing_batch

    return timing_batch


def _get_timing_fit() -> Any:
    from experiments import timing_fit

    return timing_fit


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"Output directory exists and is not empty: {out_dir}"
            )


def load_bundle(
    base_dir: Path | str,
    predictive_dir: Path | str,
    fit_dir: Path | str,
    compact_dir: Path | str,
    trained_dir: Path | str,
    name: str,
    *,
    compact_source: str = COMPACT_SOURCE,
    expected_h0_size: int = COMPACT_STATE_SIZE,
) -> Dict[str, Any]:
    """Load a frozen J678 wide bundle with default zero ``bridge [7, 33]``.

    ``trained_dir`` is the J678 ``wide`` directory itself.
    """
    jgm = _get_joint_goal_memory()
    cl = _get_compact_live()
    pe = _get_predictive_eval()
    te = _get_timing_eval()

    name_str = str(name)
    orig = jgm.load_policy(base_dir, predictive_dir, fit_dir, FAMILY, name_str)
    pred_seed = int(cl.POLICY_TO_PREDICTIVE_SEED[name_str])
    ckpt_path = Path(compact_dir) / compact_source / "jepa" / f"{pred_seed}.npz"
    params, target = pe.load_checkpoint(ckpt_path)
    orig_aug = cl.swap_predictor_bundle(
        orig,
        params,
        target,
        name=name_str,
        expected_h0_size=expected_h0_size,
    )
    bundle = dict(
        te.load_trained_bundle(
            trained_dir,
            name_str,
            orig_aug,
            full_state_size=expected_h0_size,
        )
    )
    h0_size = int(bundle["h0"].shape[0])
    if h0_size != expected_h0_size:
        raise ValueError(
            f"Expected compact h0 size {expected_h0_size} for {name_str!r}, got {h0_size}"
        )
    bundle[BRIDGE_KEY] = jnp.zeros(BRIDGE_SHAPE, dtype=jnp.float32)
    return bundle


def _step_features(
    bundle: Mapping[str, Any],
    obs_2d: jax.Array,
    st_2d: jax.Array,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute ``(next_state_2d, frozen_logits, state_feat, pred_feat)``.

    Calls ``live_predictor.features`` exactly once.
    """
    lp = _get_live_predictor()
    prev_prior = st_2d[:, :-1]
    prev_visible = st_2d[:, -1:]

    next_prior, base_logits, existing_feat = lp.features(
        bundle["base"],
        bundle["params"],
        bundle["target"],
        obs_2d,
        prev_prior,
        arm="normal",
    )

    raw_goal = obs_2d[:, OBS_DIM : 2 * OBS_DIM]
    goal_norm_sq = jnp.sum(raw_goal**2, axis=-1, keepdims=True)
    visible = (goal_norm_sq > 0).astype(jnp.float32)
    goal_norm = jnp.sqrt(goal_norm_sq)

    next_base_state = next_prior[:, :BASE_DIM]
    ones = jnp.ones_like(next_base_state[:, :1])
    aug = jnp.concatenate([next_base_state, ones], axis=-1)

    vis_feat = jnp.concatenate(
        [(1.0 - visible) * aug, (1.0 - prev_visible) * existing_feat],
        axis=-1,
    )
    rm = jnp.asarray(bundle["read_map"], dtype=jnp.float32)
    frozen_logits = base_logits + vis_feat @ rm.T

    state_feat = prev_visible * goal_norm * aug
    pred_feat = prev_visible * existing_feat
    next_state_2d = jnp.concatenate([next_prior, visible], axis=-1)
    return next_state_2d, frozen_logits, state_feat, pred_feat


def step(
    bundle: Mapping[str, Any],
    observation: jax.Array,
    state: jax.Array,
    *,
    arm: str = "prediction",
) -> recurrent.StepOutput:
    """Single streaming step returning ``recurrent.StepOutput``."""
    if arm not in VALID_ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {VALID_ARMS}")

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

    next_state_2d, frozen_logits, state_feat, pred_feat = _step_features(
        bundle, obs_2d, st_2d
    )

    if arm == "zero":
        logits_2d = frozen_logits
    else:
        bridge = jnp.asarray(bundle[BRIDGE_KEY], dtype=jnp.float32)
        if bridge.shape != BRIDGE_SHAPE:
            raise ValueError(
                f"Expected bridge shape {BRIDGE_SHAPE}, got {tuple(bridge.shape)}"
            )
        b_feat = state_feat if arm == "state" else pred_feat
        logits_2d = frozen_logits + b_feat @ bridge.T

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


def precompute_features(
    bundle: Mapping[str, Any],
    obs_np: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute ``(frozen_logits, state_feat, pred_feat)`` by batched scan."""
    obs = jnp.asarray(obs_np, dtype=jnp.float32)
    n_examples = obs.shape[0]
    h0 = jnp.asarray(bundle["h0"], dtype=jnp.float32)
    init_state = jnp.broadcast_to(h0[None, :], (n_examples, h0.shape[0]))

    def _scan_step(
        state: jax.Array, obs_t: jax.Array
    ) -> Tuple[jax.Array, Tuple[jax.Array, jax.Array, jax.Array]]:
        next_state, frozen_logits, state_feat, pred_feat = _step_features(
            bundle, obs_t, state
        )
        return next_state, (frozen_logits, state_feat, pred_feat)

    obs_tb = jnp.swapaxes(obs, 0, 1)
    with jax.default_matmul_precision("highest"):
        _, (logits_tb, state_tb, pred_tb) = jax.lax.scan(
            _scan_step, init_state, obs_tb
        )
    frozen_logits = np.asarray(jnp.swapaxes(logits_tb, 0, 1), dtype=np.float32)
    state_feat = np.asarray(jnp.swapaxes(state_tb, 0, 1), dtype=np.float32)
    pred_feat = np.asarray(jnp.swapaxes(pred_tb, 0, 1), dtype=np.float32)
    return frozen_logits, state_feat, pred_feat


def fit_bridge(
    frozen_logits_np: np.ndarray,
    bridge_feat_np: np.ndarray,
    actions_np: np.ndarray,
    valid_np: np.ndarray,
    *,
    fit_seed: int,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
) -> Tuple[jax.Array, Dict[str, Any]]:
    """Optimize only the zero-initialized ``(7, 33)`` FP32 ``bridge`` matrix."""
    n_examples, seq_len, _ = frozen_logits_np.shape
    bridge = jnp.zeros(BRIDGE_SHAPE, dtype=jnp.float32)
    optimizer = optax.adam(learning_rate=learning_rate)
    opt_state = optimizer.init(bridge)

    def _loss_fn(
        w: jax.Array,
        f_logits: jax.Array,
        b_feat: jax.Array,
        act_b: jax.Array,
        valid_b: jax.Array,
    ) -> jax.Array:
        logits = f_logits + jnp.einsum("btf,cf->btc", b_feat, w)
        token_ce = optax.softmax_cross_entropy_with_integer_labels(logits, act_b)
        mask = valid_b.astype(jnp.float32)
        denom = jnp.maximum(jnp.sum(mask), 1.0)
        return jnp.sum(token_ce * mask) / denom

    @jax.jit
    def _update(
        w: jax.Array,
        o_state: optax.OptState,
        f_logits: jax.Array,
        b_feat: jax.Array,
        act_b: jax.Array,
        valid_b: jax.Array,
    ) -> Tuple[jax.Array, optax.OptState, jax.Array]:
        loss, grad = jax.value_and_grad(_loss_fn)(w, f_logits, b_feat, act_b, valid_b)
        updates, new_o_state = optimizer.update(grad, o_state, w)
        new_w = optax.apply_updates(w, updates)
        return new_w, new_o_state, loss

    rng = np.random.default_rng(10000 + int(fit_seed))
    epoch_losses = []
    total_steps = 0
    total_valid_tokens = 0

    with jax.default_matmul_precision("highest"):
        for _epoch in range(int(epochs)):
            perm = rng.permutation(n_examples)
            loss_sum = 0.0
            valid_sum = 0
            for start in range(0, n_examples, int(batch_size)):
                idx = perm[start : start + int(batch_size)]
                fl_b = jnp.asarray(frozen_logits_np[idx], dtype=jnp.float32)
                bf_b = jnp.asarray(bridge_feat_np[idx], dtype=jnp.float32)
                act_b = jnp.asarray(actions_np[idx], dtype=jnp.int32)
                val_b = jnp.asarray(valid_np[idx], dtype=bool)
                bridge, opt_state, loss = _update(
                    bridge, opt_state, fl_b, bf_b, act_b, val_b
                )
                n_val = int(valid_np[idx].sum())
                loss_sum += float(loss) * n_val
                valid_sum += n_val
                total_steps += 1
            total_valid_tokens += valid_sum
            epoch_losses.append(loss_sum / max(valid_sum, 1))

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


def _save_bridge_npz(path: Path, bridge: jax.Array) -> None:
    arr = np.asarray(bridge, dtype=np.float32)
    if arr.shape != BRIDGE_SHAPE or arr.dtype == object or not np.all(np.isfinite(arr)):
        raise ValueError(f"Invalid bridge array for saving: shape={arr.shape}, dtype={arr.dtype}")
    np.savez(path, **{BRIDGE_KEY: arr})


def run_visible_bridge(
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
    """Fit ``state`` and ``prediction`` 7x33 bridges for all expected policies."""
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)

    tb = _get_timing_batch()
    tf = _get_timing_fit()
    batch = tb.build(seeds=tuple(int(s) for s in seeds))
    obs_np, act_np, valid_np = tf._validate_batch(batch)

    out_path.mkdir(parents=True, exist_ok=True)
    for arm in FIT_ARMS:
        (out_path / arm).mkdir(parents=True, exist_ok=True)

    policies_summary: Dict[str, Dict[str, Any]] = {arm: {} for arm in FIT_ARMS}
    saved_paths: Dict[str, Dict[str, str]] = {arm: {} for arm in FIT_ARMS}
    compact_h0_sizes: Dict[str, int] = {}

    for name in expected_names:
        name_str = str(name)
        fit_seed = tf._fit_seed_from_name(name_str)
        bundle = load_bundle(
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

        frozen_logits_np, state_feat_np, pred_feat_np = precompute_features(
            bundle, obs_np
        )
        feats = {"state": state_feat_np, "prediction": pred_feat_np}

        for arm in FIT_ARMS:
            bridge, metrics = fit_bridge(
                frozen_logits_np,
                feats[arm],
                act_np,
                valid_np,
                fit_seed=fit_seed,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
            )
            metrics["arm"] = arm
            metrics["compact_source"] = compact_source
            metrics["compact_h0_size"] = compact_h0_sizes[name_str]
            metrics["n_seeds"] = len(seeds)
            npz_path = out_path / arm / f"{name_str}.npz"
            _save_bridge_npz(npz_path, bridge)
            policies_summary[arm][name_str] = metrics
            saved_paths[arm][name_str] = str(npz_path)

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
        "arms": list(FIT_ARMS),
        "policies": policies_summary,
        "paths": saved_paths,
    }
    metrics_path = out_path / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.visible_bridge",
        description=f"{EXPERIMENT_ID} trained 7x33 visible-goal JEPA bridge.",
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
    _refuse_overwrite(args.out)
    result = run_visible_bridge(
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
