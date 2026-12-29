"""J698-register-fit: Fit the 65-param goal-register gate via action-only imitation.

Trains only the zero-initialized FP32 ``gate`` vector (shape ``(65,)``) on top
of the frozen J678 wide compact controller augmented by ``goal_register.augment``.
Uses ``goal_register.step(..., arm="learned")`` inside ``jax.lax.scan`` over
paired retain/revise batches derived from the early rows of ``timing_batch.build``.

All sibling ``experiments.*`` imports are lazy for mock testing.

CLI:
    python -m experiments.register_fit \\
        --base DIR --predictive DIR --fit DIR --compact DIR --trained DIR --out NEW_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

EXPERIMENT_ID: str = "J698-register-fit"
FAMILY: str = "goal_register"
COMPACT_SOURCE: str = "augmented"
COMPACT_STATE_SIZE: int = 71
GOAL_START: int = 32
GOAL_END: int = 64
REVISE_TICKS: int = 2
ZERO_AFTER_TICK: int = 3
GATE_SHAPE: Tuple[int, ...] = (65,)
GATE_KEY: str = "gate"
ARM: str = "learned"

EXPECTED_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)
TRAIN_SEEDS: Tuple[int, ...] = tuple(range(640000, 640128))
N_DELAYS: int = 2
N_ORDERS: int = 2
N_GOALS: int = 2
EPOCHS: int = 4
BATCH_SIZE: int = 64
LEARNING_RATE: float = 0.01
RNG_OFFSET: int = 10000


def _get_goal_register() -> Any:
    from experiments import goal_register

    return goal_register


def _get_visible_bridge() -> Any:
    from experiments import visible_bridge

    return visible_bridge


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


def transform_timing_batch(
    obs: np.ndarray,
    actions: np.ndarray,
    valid: np.ndarray,
    *,
    n_seeds: int,
    n_delays: int = N_DELAYS,
    n_orders: int = N_ORDERS,
    n_goals: int = N_GOALS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a paired early/late timing batch into retain+revise training rows.

    Takes early rows only (even indices), reshapes to
    ``(seed, delay, order, goal, mode, ...)``, duplicates for ``retain`` and
    ``revise``, replaces ``revise`` goal ticks ``0..1`` from the paired opposite
    goal early row, and zeros goal slice ``[32:64]`` for ``t >= 3`` in both.
    All action labels and valid masks are preserved unchanged.
    """
    obs_early = np.asarray(obs[::2], dtype=np.float32)
    act_early = np.asarray(actions[::2], dtype=np.int32)
    val_early = np.asarray(valid[::2], dtype=bool)

    n_early = obs_early.shape[0]
    denom = int(n_seeds) * int(n_delays) * int(n_orders) * int(n_goals)
    if denom <= 0 or n_early % denom != 0:
        raise ValueError(
            f"Early batch size {n_early} is not divisible by "
            f"n_seeds*n_delays*n_orders*n_goals={denom}"
        )
    n_modes = n_early // denom
    seq_len, obs_dim = obs_early.shape[1], obs_early.shape[2]

    grid_shape = (int(n_seeds), int(n_delays), int(n_orders), int(n_goals), n_modes)
    obs_grid = obs_early.reshape(*grid_shape, seq_len, obs_dim)

    retain_obs = obs_grid.copy()
    revise_obs = obs_grid.copy()

    # Replace revise first two goal ticks from paired opposite goal early row.
    revise_obs[:, :, :, :, :, :REVISE_TICKS, GOAL_START:GOAL_END] = obs_grid[
        :, :, :, ::-1, :, :REVISE_TICKS, GOAL_START:GOAL_END
    ]

    # Zero goal slice from t >= 3 for BOTH retain and revise.
    retain_obs[:, :, :, :, :, ZERO_AFTER_TICK:, GOAL_START:GOAL_END] = 0.0
    revise_obs[:, :, :, :, :, ZERO_AFTER_TICK:, GOAL_START:GOAL_END] = 0.0

    retain_flat = retain_obs.reshape(n_early, seq_len, obs_dim)
    revise_flat = revise_obs.reshape(n_early, seq_len, obs_dim)

    out_obs = np.concatenate([retain_flat, revise_flat], axis=0)
    out_act = np.concatenate([act_early, act_early], axis=0)
    out_val = np.concatenate([val_early, val_early], axis=0)
    return out_obs, out_act, out_val


def _loss_fn(
    gate: jax.Array,
    bundle: Any,
    obs_b: jax.Array,
    act_b: jax.Array,
    val_b: jax.Array,
    goal_register: Any,
) -> jax.Array:
    """Valid-token mean cross-entropy via scan over goal_register.step."""
    aug_bundle = goal_register.augment(bundle, gate)
    h0 = jnp.asarray(aug_bundle["h0"], dtype=jnp.float32)
    batch_size = obs_b.shape[0]
    init_state = jnp.broadcast_to(h0[None, :], (batch_size,) + h0.shape)

    def _scan_body(state: jax.Array, obs_t: jax.Array) -> Tuple[jax.Array, jax.Array]:
        out = goal_register.step(aug_bundle, obs_t, state, arm=ARM)
        return out.state, out.logits

    obs_t_major = jnp.swapaxes(obs_b, 0, 1)  # [T, B, D]
    _, logits_t_major = jax.lax.scan(_scan_body, init_state, obs_t_major)
    logits = jnp.swapaxes(logits_t_major, 0, 1)  # [B, T, A]

    ce = optax.softmax_cross_entropy_with_integer_labels(logits, act_b)
    mask = val_b.astype(jnp.float32)
    return jnp.sum(ce * mask) / jnp.maximum(jnp.sum(mask), 1.0)


@jax.default_matmul_precision("highest")
def fit_gate(
    bundle: Any,
    obs_np: np.ndarray,
    actions_np: np.ndarray,
    valid_np: np.ndarray,
    *,
    fit_seed: int,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    goal_register: Any = None,
) -> Tuple[jax.Array, Dict[str, Any]]:
    """Optimize only the zero-initialized FP32 ``gate`` vector (65,)."""
    gr = _get_goal_register() if goal_register is None else goal_register
    n_examples, seq_len = int(obs_np.shape[0]), int(obs_np.shape[1])

    gate = jnp.zeros(GATE_SHAPE, dtype=jnp.float32)
    optimizer = optax.adam(float(learning_rate))
    opt_state = optimizer.init(gate)

    @jax.jit
    def _update(
        g: jax.Array,
        o_state: optax.OptState,
        obs_b: jax.Array,
        act_b: jax.Array,
        val_b: jax.Array,
    ) -> Tuple[jax.Array, optax.OptState, jax.Array, jax.Array]:
        loss, grads = jax.value_and_grad(_loss_fn)(
            g, bundle, obs_b, act_b, val_b, gr
        )
        grads_finite = jnp.all(jnp.isfinite(grads))
        updates, new_o_state = optimizer.update(grads, o_state, g)
        new_g = optax.apply_updates(g, updates)
        return new_g, new_o_state, loss, grads_finite

    rng = np.random.default_rng(RNG_OFFSET + int(fit_seed))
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
            act_b = jnp.asarray(actions_np[idx], dtype=jnp.int32)
            val_b = jnp.asarray(valid_np[idx], dtype=bool)
            gate, opt_state, loss, grads_finite = _update(
                gate, opt_state, obs_b, act_b, val_b
            )
            if not bool(grads_finite):
                raise FloatingPointError(
                    f"Non-finite gradients encountered at fit_seed={fit_seed}, step={total_steps}"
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
        "gate_shape": list(GATE_SHAPE),
        "gate_norm": float(jnp.linalg.norm(gate)),
    }
    return gate, metrics


def _save_gate_npz(path: Path, gate: jax.Array) -> None:
    arr = np.asarray(gate, dtype=np.float32)
    if arr.shape != GATE_SHAPE or arr.dtype == object or not np.all(np.isfinite(arr)):
        raise ValueError(
            f"Invalid gate array for saving: shape={arr.shape}, dtype={arr.dtype}"
        )
    np.savez(path, **{GATE_KEY: arr})


def run_register_fit(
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
    """Fit the goal-register gate for all expected policies and write artifacts."""
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)

    tb = _get_timing_batch()
    tf = _get_timing_fit()
    vb = _get_visible_bridge()
    gr = _get_goal_register()

    seed_tuple = tuple(int(s) for s in seeds)
    batch = tb.build(seeds=seed_tuple)
    raw_obs, raw_act, raw_val = tf._validate_batch(batch)
    obs_np, act_np, valid_np = transform_timing_batch(
        raw_obs, raw_act, raw_val, n_seeds=len(seed_tuple)
    )

    out_path.mkdir(parents=True, exist_ok=True)
    policies_summary: Dict[str, Any] = {}
    saved_paths: Dict[str, str] = {}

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
        gate, metrics = fit_gate(
            bundle,
            obs_np,
            act_np,
            valid_np,
            fit_seed=fit_seed,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            goal_register=gr,
        )
        metrics["arm"] = ARM
        metrics["n_seeds"] = len(seed_tuple)
        npz_path = out_path / f"{name_str}.npz"
        _save_gate_npz(npz_path, gate)
        policies_summary[name_str] = metrics
        saved_paths[name_str] = str(npz_path)

    summary: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "family": FAMILY,
        "compact_source": compact_source,
        "expected_h0_size": int(expected_h0_size),
        "gate_shape": list(GATE_SHAPE),
        "gate_key": GATE_KEY,
        "arm": ARM,
        "n_seeds": len(seed_tuple),
        "seed_start": int(seed_tuple[0]) if seed_tuple else None,
        "seed_end": int(seed_tuple[-1]) if seed_tuple else None,
        "n_examples": int(obs_np.shape[0]),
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
        prog="python -m experiments.register_fit",
        description=f"{EXPERIMENT_ID} goal-register gate fitting.",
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
    result = run_register_fit(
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
