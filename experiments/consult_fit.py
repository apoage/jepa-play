"""J671-consult-fit: Learn prediction-use gating without prev_visible.

Reuses the J666 absence-arrival batch pipeline:
  1. ``timing_batch.build(seeds=...)``
  2. ``arrival_fit.build_arrival_batch(...)``
  3. ``absence_arrival_fit.transform_arrival_batch(...)``

Trains both ``learned`` (``constant=False``) and ``constant`` (``constant=True``)
modes using the J666 settings (4 epochs, batch size 64, Adam 3e-4, FP32 highest,
frozen predictor ``params`` / ``target`` / ``base["w1"][:64]`` / ``base["b1"][:64]``,
``h0`` clipped to ``[-1.0, 1.0]``, same shuffle seed ``10000 + fit_seed``).

Saves ``OUT/{learned,constant}/rotated_290{1,2,3}.npz`` in J641 format plus
``gate_w`` of shape ``[33, 2]``, and writes ``OUT/metrics.json``.

All sibling ``experiments.*`` imports that may be absent in isolated tests are
lazy, and callers can inject ``batch_builder``, ``policy_loader``, ``cell``,
and ``trainer`` directly (no monkeypatching).

CLI (same as ``experiments.absence_arrival_fit``):
    python -m experiments.consult_fit \\
        --base DIR --predictive DIR --fit DIR --out NEW_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments import absence_arrival_fit
from experiments import arrival_fit
from experiments import timing_fit

EXPERIMENT_ID: str = "J671-consult-fit"
BASE_EXPERIMENT_ID: str = absence_arrival_fit.EXPERIMENT_ID
FAMILY: str = timing_fit.FAMILY
ARM: str = timing_fit.ARM
EXPECTED_POLICIES: Tuple[str, ...] = timing_fit.EXPECTED_POLICIES
TRAIN_SEEDS: Tuple[int, ...] = timing_fit.TRAIN_SEEDS
DELAYS: Tuple[int, ...] = arrival_fit.DELAYS
ORDERS: Tuple[int, ...] = arrival_fit.ORDERS
GOALS: Tuple[int, ...] = arrival_fit.GOALS
N_MODES: int = arrival_fit.N_MODES
EPOCHS: int = arrival_fit.EPOCHS
BATCH_SIZE: int = arrival_fit.BATCH_SIZE
LEARNING_RATE: float = arrival_fit.LEARNING_RATE
GATE_W_SHAPE: Tuple[int, int] = (33, 2)
MODES: Tuple[str, ...] = ("learned", "constant")


def _get_timing_batch() -> Any:
    from experiments import timing_batch

    return timing_batch


def _get_joint_goal_memory() -> Any:
    from experiments import joint_goal_memory

    return joint_goal_memory


def _get_consult_cell() -> Any:
    from experiments import consult_cell

    return consult_cell


def _save_policy_npz(
    path: Path,
    base: Mapping[str, jax.Array],
    read_map: jax.Array,
    gate_w: jax.Array,
) -> None:
    """Save ``base`` keys plus ``read_map`` and ``gate_w`` as a non-object NPZ file."""
    payload: Dict[str, np.ndarray] = {}
    for k, v in base.items():
        if k in ("read_map", "gate_w"):
            raise ValueError(f"base dict unexpectedly contains {k!r}")
        arr = np.asarray(v)
        if arr.dtype == object:
            raise ValueError(f"Object dtype not allowed for key {k!r}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in key {k!r}")
        payload[str(k)] = arr

    rm_arr = np.asarray(read_map, dtype=np.float32)
    if rm_arr.dtype == object or not np.all(np.isfinite(rm_arr)):
        raise ValueError("Invalid read_map array for saving")
    payload["read_map"] = rm_arr

    gw_arr = np.asarray(gate_w, dtype=np.float32)
    if gw_arr.shape != GATE_W_SHAPE:
        raise ValueError(f"Expected gate_w shape {GATE_W_SHAPE}, got {gw_arr.shape}")
    if gw_arr.dtype == object or not np.all(np.isfinite(gw_arr)):
        raise ValueError("Invalid gate_w array for saving")
    payload["gate_w"] = gw_arr

    np.savez(path, **payload)


def train_policy(
    bundle: Mapping[str, Any],
    batch: Mapping[str, Any],
    *,
    fit_seed: int,
    constant: bool = False,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    cell: Any = None,
) -> Tuple[Dict[str, jax.Array], jax.Array, jax.Array, Dict[str, Any]]:
    """Fine-tune ``base``, ``read_map``, and ``gate_w`` using ``consult_cell``.

    When ``constant=True``, ``gate_w`` gradients are zeroed so the saved
    ``gate_w`` remains at zero init while the cell uses fixed 0.5 gates.
    Returns ``(final_base, final_read_map, final_gate_w, metrics)``.
    """
    active_cell = cell if cell is not None else _get_consult_cell()
    obs_np, act_np, valid_np = timing_fit._validate_batch(batch)
    n_examples, seq_len, _ = obs_np.shape

    base_init = {
        k: jnp.asarray(v, dtype=jnp.float32) for k, v in bundle["base"].items()
    }
    pred_params = {
        k: jnp.asarray(v, dtype=jnp.float32) for k, v in bundle["params"].items()
    }
    target_params = {
        k: jnp.asarray(v, dtype=jnp.float32) for k, v in bundle["target"].items()
    }
    read_map_init = jnp.asarray(bundle["read_map"], dtype=jnp.float32)
    gate_w_init = jnp.zeros(GATE_W_SHAPE, dtype=jnp.float32)

    trainable = {
        "base": base_init,
        "read_map": read_map_init,
        "gate_w": gate_w_init,
    }
    optimizer = optax.adam(learning_rate=learning_rate)
    opt_state = optimizer.init(trainable)

    def _loss_fn(
        tr: Dict[str, Any],
        obs_b: jax.Array,
        act_b: jax.Array,
        valid_b: jax.Array,
    ) -> jax.Array:
        b_size = obs_b.shape[0]
        h0 = active_cell.initial_state(tr["base"], pred_params)
        init_state = jnp.broadcast_to(h0[None, :], (b_size, h0.shape[0]))

        def _scan_step(
            state: jax.Array, obs_t: jax.Array
        ) -> Tuple[jax.Array, jax.Array]:
            step_out = active_cell.step(
                tr["base"],
                pred_params,
                target_params,
                tr["read_map"],
                tr["gate_w"],
                obs_t,
                state,
                arm=ARM,
                constant=constant,
            )
            return step_out.state, step_out.logits

        obs_tb = jnp.swapaxes(obs_b, 0, 1)  # [T, B, D]
        _, logits_tb = jax.lax.scan(_scan_step, init_state, obs_tb)
        logits_bt = jnp.swapaxes(logits_tb, 0, 1)  # [B, T, C]

        token_ce = optax.softmax_cross_entropy_with_integer_labels(logits_bt, act_b)
        mask = valid_b.astype(jnp.float32)
        denom = jnp.maximum(jnp.sum(mask), 1.0)
        return jnp.sum(token_ce * mask) / denom

    @jax.jit
    def _update(
        tr: Dict[str, Any],
        o_state: optax.OptState,
        obs_b: jax.Array,
        act_b: jax.Array,
        valid_b: jax.Array,
    ) -> Tuple[Dict[str, Any], optax.OptState, jax.Array]:
        loss, grads = jax.value_and_grad(_loss_fn)(tr, obs_b, act_b, valid_b)
        gate_grad = (
            jnp.zeros_like(grads["gate_w"]) if constant else grads["gate_w"]
        )
        grads = {
            "base": timing_fit._zero_frozen_base_grads(grads["base"]),
            "read_map": grads["read_map"],
            "gate_w": gate_grad,
        }
        updates, new_o_state = optimizer.update(grads, o_state, tr)
        new_tr = optax.apply_updates(tr, updates)
        if "h0" in new_tr["base"]:
            new_base = dict(new_tr["base"])
            new_base["h0"] = jnp.clip(
                new_base["h0"], -timing_fit.H0_CLIP, timing_fit.H0_CLIP
            )
            new_tr = {
                "base": new_base,
                "read_map": new_tr["read_map"],
                "gate_w": new_tr["gate_w"],
            }
        return new_tr, new_o_state, loss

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
                obs_b = jnp.asarray(obs_np[idx], dtype=jnp.float32)
                act_b = jnp.asarray(act_np[idx], dtype=jnp.int32)
                valid_b = jnp.asarray(valid_np[idx], dtype=bool)
                trainable, opt_state, loss = _update(
                    trainable, opt_state, obs_b, act_b, valid_b
                )
                n_val = int(valid_np[idx].sum())
                loss_sum += float(loss) * n_val
                valid_sum += n_val
                total_steps += 1
            total_valid_tokens += valid_sum
            epoch_losses.append(loss_sum / max(valid_sum, 1))

    mode = "constant" if constant else "learned"
    metrics: Dict[str, Any] = {
        "fit_seed": int(fit_seed),
        "mode": mode,
        "constant": bool(constant),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "n_examples": int(n_examples),
        "seq_len": int(seq_len),
        "total_steps": int(total_steps),
        "total_valid_tokens": int(total_valid_tokens),
        "epoch_losses": epoch_losses,
        "final_loss": float(epoch_losses[-1]) if epoch_losses else None,
    }
    return trainable["base"], trainable["read_map"], trainable["gate_w"], metrics


def run_consult_fit(
    base_dir: Path | str,
    predictive_dir: Path | str,
    fit_dir: Path | str,
    *,
    out_dir: Path | str,
    expected_names: Sequence[str] = EXPECTED_POLICIES,
    seeds: Sequence[int] = TRAIN_SEEDS,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    delays: Sequence[int] = DELAYS,
    n_orders: int = len(ORDERS),
    n_goals: int = len(GOALS),
    n_modes: int = N_MODES,
    batch_builder: Optional[Callable[..., Dict[str, Any]]] = None,
    policy_loader: Optional[Callable[..., Mapping[str, Any]]] = None,
    cell: Any = None,
    trainer: Optional[
        Callable[..., Tuple[Mapping[str, Any], Any, Any, Dict[str, Any]]]
    ] = None,
) -> Dict[str, Any]:
    """Run J671 learned and constant consult-gate fine-tuning."""
    out_path = Path(out_dir)
    timing_fit._refuse_overwrite(out_path)

    build_fn = batch_builder if batch_builder is not None else _get_timing_batch().build
    load_fn = (
        policy_loader
        if policy_loader is not None
        else _get_joint_goal_memory().load_policy
    )
    train_fn = trainer if trainer is not None else train_policy

    base_batch = build_fn(seeds=seeds)
    arrival_batch = arrival_fit.build_arrival_batch(
        base_batch,
        delays=delays,
        n_orders=n_orders,
        n_goals=n_goals,
        n_modes=n_modes,
    )
    batch = absence_arrival_fit.transform_arrival_batch(
        arrival_batch,
        delays=delays,
        n_orders=n_orders,
        n_goals=n_goals,
        n_modes=n_modes,
    )

    out_path.mkdir(parents=True, exist_ok=True)
    mode_metrics: Dict[str, Dict[str, Any]] = {}
    mode_paths: Dict[str, Dict[str, str]] = {}

    for mode in MODES:
        is_constant = mode == "constant"
        mode_dir = out_path / mode
        mode_dir.mkdir(parents=True, exist_ok=True)
        policy_metrics: Dict[str, Any] = {}
        saved_paths: Dict[str, str] = {}

        for name in expected_names:
            name_str = str(name)
            fit_seed = timing_fit._fit_seed_from_name(name_str)
            bundle = load_fn(base_dir, predictive_dir, fit_dir, FAMILY, name_str)
            trained_base, trained_rm, trained_gw, metrics = train_fn(
                bundle,
                batch,
                fit_seed=fit_seed,
                constant=is_constant,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                cell=cell,
            )
            npz_path = mode_dir / f"{name_str}.npz"
            _save_policy_npz(npz_path, trained_base, trained_rm, trained_gw)
            policy_metrics[name_str] = metrics
            saved_paths[name_str] = str(npz_path)

        mode_metrics[mode] = policy_metrics
        mode_paths[mode] = saved_paths

    n_examples = int(len(batch["obs"]))
    n_early = n_examples // 4
    summary: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "base_experiment_id": BASE_EXPERIMENT_ID,
        "family": FAMILY,
        "arm": ARM,
        "gate_w_shape": list(GATE_W_SHAPE),
        "n_train_seeds": len(seeds),
        "n_base_examples": int(len(base_batch["obs"])),
        "n_arrival_examples": int(len(arrival_batch["obs"])),
        "n_examples": n_examples,
        "n_replaced_examples": n_early,
        "n_unchanged_examples": n_examples - n_early,
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "modes": mode_metrics,
        "paths": mode_paths,
    }
    metrics_path = out_path / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.consult_fit",
        description=(
            f"{EXPERIMENT_ID} learned and constant prediction-use gating fine-tuning."
        ),
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--predictive", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    timing_fit._refuse_overwrite(args.out)
    result = run_consult_fit(
        args.base,
        args.predictive,
        args.fit,
        out_dir=args.out,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
