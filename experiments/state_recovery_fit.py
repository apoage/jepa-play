"""J635-resume-fit: Fit paired state_map [32, 72] on frozen J621 normal trajectories.

Freezes J464 base, J598 predictor, and J621 normal read_map per device.
Builds delayed-goal triplets (early, late, never) via ``vector_batch.build``
for seeds ``635000..635063`` and delays ``(1, 2)``. Scans unadjusted J621
normal using ``jax.lax.scan`` calling ``visibility_cell.step``, detects the
single valid rising edge (``prev_visible: 0 -> 1``) per late row, and fits a
ridge-regularized linear state adjustment:

    W = jnp.linalg.solve(X.T @ X + 0.1 * I, X.T @ Y).T

in FP32 (unnormalized), where ``X`` is the 72-dim design vector at the late
reveal tick (using late updated base ``[:32]``, raw goal ``[32:64]``,
``one_hot(predicted_action, 7)``, and constant ``1``), and ``Y = early_base - late_base``.

Also fits a shuffled-target control using
``jax.random.permutation(jax.random.PRNGKey(635), Y, axis=0)``.

Writes ``OUT/{normal,shuffled}/rotated_290{1,2,3}.npz`` (key ``state_map``
only, FP32 ``(32, 72)``) and ``OUT/metrics.json`` with training residuals and
counts. No model selection.

CLI:
    python -m experiments.state_recovery_fit --base DIR --predictive DIR --fit DIR --out NEW_DIR
"""

from __future__ import annotations
from experiments.resume_cell import design

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

EXPERIMENT_ID: str = "J635-resume-fit"
EXPECTED_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)
TRAIN_ARMS: Tuple[str, ...] = ("normal", "shuffled")
TRAIN_SEEDS: Tuple[int, ...] = tuple(range(635000, 635064))
TRAIN_DELAYS: Tuple[int, ...] = (1, 2)

BASE_DIM: int = 32
OBS_DIM: int = 32
NUM_ACTIONS: int = 7
DESIGN_DIM: int = BASE_DIM + OBS_DIM + NUM_ACTIONS + 1  # 72
STATE_MAP_SHAPE: Tuple[int, int] = (BASE_DIM, DESIGN_DIM)  # (32, 72)
STATE_MAP_KEY: str = "state_map"
RIDGE_LAMBDA: float = 0.1
SHUFFLE_SEED: int = 635


def _get_visibility_cell() -> Any:
    from experiments import visibility_cell

    return visibility_cell


def _get_visibility_eval() -> Any:
    from experiments import visibility_eval

    return visibility_eval


def _get_visibility_fit() -> Any:
    from experiments import visibility_fit

    return visibility_fit


def _get_vector_batch() -> Any:
    from experiments import vector_batch

    return vector_batch


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"Output directory exists and is not empty: {out_dir}"
            )


def _save_state_map(path: Path, state_map: jax.Array) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(state_map, dtype=np.float32)
    if tuple(arr.shape) != STATE_MAP_SHAPE:
        raise ValueError(
            f"Expected {STATE_MAP_KEY} shape {STATE_MAP_SHAPE}, got {arr.shape}"
        )
    if not bool(np.all(np.isfinite(arr))):
        raise FloatingPointError(
            f"Non-finite values in {STATE_MAP_KEY} before saving to {path}"
        )
    np.savez(path, **{STATE_MAP_KEY: arr})


def _scan_unadjusted(
    base: Mapping[str, jax.Array],
    params: Mapping[str, jax.Array],
    target: Mapping[str, jax.Array],
    read_map: jax.Array,
    obs_bt: jax.Array,
    *,
    visibility_cell: Any,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Scan unadjusted J621 normal over ``obs_bt [B, T, 78]``.

    Returns:
      - ``next_states``: ``float32 [B, T, S]``
      - ``actions``: ``int32 [B, T]``
      - ``prev_visible``: ``float32 [B, T]``
    """
    batch_size = obs_bt.shape[0]
    obs_tb = jnp.swapaxes(jnp.asarray(obs_bt, dtype=jnp.float32), 0, 1)
    s0 = jnp.asarray(visibility_cell.initial_state(base, params), dtype=jnp.float32)
    init_state = jnp.broadcast_to(s0, (batch_size, s0.shape[0]))

    def _body(
        state: jax.Array,
        obs_t: jax.Array,
    ) -> Tuple[jax.Array, Tuple[jax.Array, jax.Array, jax.Array]]:
        prev_vis = state[:, -1]
        out = visibility_cell.step(
            base, params, target, read_map, obs_t, state, arm="normal"
        )
        return out.state, (out.state, out.action, prev_vis)

    _, (states_tb, actions_tb, prev_vis_tb) = jax.lax.scan(_body, init_state, obs_tb)
    return (
        jnp.swapaxes(states_tb, 0, 1),
        jnp.swapaxes(actions_tb, 0, 1),
        jnp.swapaxes(prev_vis_tb, 0, 1),
    )


def assert_triplet_alignment(
    early_obs: np.ndarray,
    late_obs: np.ndarray,
    early_actions: np.ndarray,
    late_actions: np.ndarray,
    reveal_ticks: np.ndarray,
) -> None:
    """Assert matched observations (except goal) through reveal and actions before reveal."""
    n = reveal_ticks.shape[0]
    for i in range(n):
        r = int(reveal_ticks[i])
        # All observation dimensions except goal [32:64] must match through tick r (inclusive).
        if not np.array_equal(early_obs[i, : r + 1, :OBS_DIM], late_obs[i, : r + 1, :OBS_DIM]):
            raise AssertionError(f"Row {i}: early/late obs[:32] mismatch through reveal tick {r}")
        if not np.array_equal(
            early_obs[i, : r + 1, 2 * OBS_DIM :],
            late_obs[i, : r + 1, 2 * OBS_DIM :],
        ):
            raise AssertionError(f"Row {i}: early/late obs[64:] mismatch through reveal tick {r}")
        # Canonical action history must match strictly before reveal tick r.
        if r > 0 and not np.array_equal(early_actions[i, :r], late_actions[i, :r]):
            raise AssertionError(f"Row {i}: early/late action history mismatch before reveal tick {r}")


def extract_paired_dataset(
    base: Mapping[str, jax.Array],
    params: Mapping[str, jax.Array],
    target: Mapping[str, jax.Array],
    read_map: jax.Array,
    batch: Mapping[str, np.ndarray],
    *,
    visibility_cell: Any,
) -> Tuple[jax.Array, jax.Array, np.ndarray]:
    """Scan triplets and return paired ``(X [N, 72], Y [N, 32], reveal_ticks [N])``."""
    with jax.default_matmul_precision("highest"):
        obs = np.asarray(batch["obs"], dtype=np.float32)
        actions = np.asarray(batch["actions"], dtype=np.int32)
        valid = np.asarray(batch["valid"], dtype=bool)

        if obs.shape[0] % 3 != 0:
            raise ValueError(f"Expected triplet batch size divisible by 3, got {obs.shape[0]}")

        early_obs = obs[0::3]
        late_obs = obs[1::3]
        early_actions = actions[0::3]
        late_actions = actions[1::3]
        late_valid = valid[1::3]

        early_states, _, _ = _scan_unadjusted(
            base, params, target, read_map, early_obs, visibility_cell=visibility_cell
        )
        late_states, late_pred_actions, late_prev_vis = _scan_unadjusted(
            base, params, target, read_map, late_obs, visibility_cell=visibility_cell
        )

        late_next_vis = np.asarray(late_states[:, :, -1])
        late_prev_vis_np = np.asarray(late_prev_vis)
        rising = (late_prev_vis_np == 0.0) & (late_next_vis == 1.0) & late_valid
        counts = np.sum(rising, axis=1)
        if not np.all(counts == 1):
            bad = np.where(counts != 1)[0]
            raise AssertionError(
                f"Expected exactly 1 valid rising tick per late row; bad rows {bad[:10].tolist()} "
                f"with counts {counts[bad[:10]].tolist()}"
            )

        reveal_ticks = np.argmax(rising, axis=1).astype(np.int32)
        assert_triplet_alignment(
            early_obs, late_obs, early_actions, late_actions, reveal_ticks
        )

        row_idx = jnp.arange(reveal_ticks.shape[0], dtype=jnp.int32)
        tick_idx = jnp.asarray(reveal_ticks, dtype=jnp.int32)

        late_state_r = late_states[row_idx, tick_idx, :]
        early_state_r = early_states[row_idx, tick_idx, :]
        late_obs_r = jnp.asarray(late_obs, dtype=jnp.float32)[row_idx, tick_idx, :]
        late_pred_action_r = late_pred_actions[row_idx, tick_idx]

        X = design(late_state_r, late_obs_r, late_pred_action_r)
        Y = early_state_r[:, :BASE_DIM] - late_state_r[:, :BASE_DIM]
        return X, Y, reveal_ticks


def ridge_fit(
    X: jax.Array,
    Y: jax.Array,
    *,
    ridge_lambda: float = RIDGE_LAMBDA,
) -> jax.Array:
    """Solve ``W = (X^T X + lambda * I)^{-1} X^T Y`` transposed to ``[32, 72]`` in FP32."""
    with jax.default_matmul_precision("highest"):
        X_f = jnp.asarray(X, dtype=jnp.float32)
        Y_f = jnp.asarray(Y, dtype=jnp.float32)
        eye = jnp.eye(X_f.shape[1], dtype=jnp.float32)
        W_t = jnp.linalg.solve(X_f.T @ X_f + ridge_lambda * eye, X_f.T @ Y_f)
        return W_t.T


def residual_metrics(
    X: jax.Array,
    Y: jax.Array,
    W: jax.Array,
) -> Dict[str, float | int]:
    """Compute training residual summary statistics for ``Y_hat = X @ W.T``."""
    with jax.default_matmul_precision("highest"):
        X_f = jnp.asarray(X, dtype=jnp.float32)
        Y_f = jnp.asarray(Y, dtype=jnp.float32)
        W_f = jnp.asarray(W, dtype=jnp.float32)
        err = X_f @ W_f.T - Y_f
        mse = float(jnp.mean(err**2))
        rmse = float(jnp.sqrt(mse))
        max_abs = float(jnp.max(jnp.abs(err)))
        target_mse = float(jnp.mean(Y_f**2))
        return {
            "n_pairs": int(X_f.shape[0]),
            "mse": mse,
            "rmse": rmse,
            "max_abs": max_abs,
            "target_mse": target_mse,
            "w_frobenius": float(jnp.linalg.norm(W_f)),
        }


def fit_policy(
    X: jax.Array,
    Y: jax.Array,
    *,
    ridge_lambda: float = RIDGE_LAMBDA,
    shuffle_seed: int = SHUFFLE_SEED,
) -> Tuple[Dict[str, jax.Array], Dict[str, Dict[str, float | int]]]:
    """Fit ``normal`` and ``shuffled`` state maps from paired ``(X, Y)``."""
    W_normal = ridge_fit(X, Y, ridge_lambda=ridge_lambda)
    Y_shuf = jax.random.permutation(
        jax.random.PRNGKey(shuffle_seed), jnp.asarray(Y, dtype=jnp.float32), axis=0
    )
    W_shuffled = ridge_fit(X, Y_shuf, ridge_lambda=ridge_lambda)
    weights = {"normal": W_normal, "shuffled": W_shuffled}
    metrics = {
        "normal": residual_metrics(X, Y, W_normal),
        "shuffled": residual_metrics(X, Y_shuf, W_shuffled),
    }
    return weights, metrics


def run_fit(
    base_dir: Path | str,
    predictive_dir: Path | str,
    fit_dir: Path | str,
    out_dir: Path | str,
    *,
    seeds: Sequence[int] = TRAIN_SEEDS,
    delays: Sequence[int] = TRAIN_DELAYS,
    policy_names: Sequence[str] = EXPECTED_POLICIES,
    ridge_lambda: float = RIDGE_LAMBDA,
    shuffle_seed: int = SHUFFLE_SEED,
) -> Dict[str, Any]:
    """Load sources and J621 normal maps, fit paired state maps, and save outputs."""
    with jax.default_matmul_precision("highest"):
        out_path = Path(out_dir)
        _refuse_overwrite(out_path)

        visibility_eval = _get_visibility_eval()
        visibility_fit = _get_visibility_fit()
        visibility_cell = _get_visibility_cell()
        vector_batch = _get_vector_batch()

        read_maps = visibility_eval.load_fit_read_maps(
            fit_dir, kind="normal", expected_names=policy_names
        )
        if tuple(delays) != TRAIN_DELAYS:
            raise ValueError("Fixed vector_batch delays required")
        batch = vector_batch.build(seeds=tuple(seeds))

        all_metrics: Dict[str, Any] = {
            "experiment_id": EXPERIMENT_ID,
            "ridge_lambda": float(ridge_lambda),
            "shuffle_seed": int(shuffle_seed),
            "delays": list(delays),
            "n_seeds": len(seeds),
            "policies": {},
        }

        for name in policy_names:
            base_params, pred_params, pred_target = visibility_fit.load_sources(
                base_dir, predictive_dir, name
            )
            X, Y, reveal_ticks = extract_paired_dataset(
                base_params,
                pred_params,
                pred_target,
                read_maps[name],
                batch,
                visibility_cell=visibility_cell,
            )
            weights, policy_metrics = fit_policy(
                X, Y, ridge_lambda=ridge_lambda, shuffle_seed=shuffle_seed
            )
            for arm in TRAIN_ARMS:
                _save_state_map(out_path / arm / f"{name}.npz", weights[arm])
            all_metrics["policies"][name] = {
                "n_pairs": int(reveal_ticks.shape[0]),
                "reveal_tick_min": int(np.min(reveal_ticks)),
                "reveal_tick_max": int(np.max(reveal_ticks)),
                "arms": policy_metrics,
            }

        out_path.mkdir(parents=True, exist_ok=True)
        metrics_path = out_path / "metrics.json"
        metrics_path.write_text(json.dumps(all_metrics, indent=2) + "\n", encoding="utf-8")
        return all_metrics


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=EXPERIMENT_ID)
    parser.add_argument("--base", required=True, help="J464 base policy directory")
    parser.add_argument("--predictive", required=True, help="J598 predictive directory")
    parser.add_argument(
        "--fit",
        required=True,
        help="J621 normal map root directory containing normal/",
    )
    parser.add_argument("--out", required=True, help="New output directory")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    run_fit(args.base, args.predictive, args.fit, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
