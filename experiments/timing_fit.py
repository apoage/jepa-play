"""J641-timing-fit: Joint supervised fine-tuning of base + read_map.

Loads unmodified J621 visibility policy bundles via
``experiments.joint_goal_memory.load_policy(base, predictive, fit, "visibility", name)``
for ``rotated_2901``, ``rotated_2902``, ``rotated_2903`` and trains each
``base`` plus ``read_map`` on the batch returned by
``experiments.timing_batch.build(seeds=range(640000, 640032))``.

Frozen via zero gradients (not passed as trainable parameters):
  - predictor ``params``
  - ``target`` encoder
  - ``base["w1"][:64]`` and ``base["b1"][:64]``

After each Adam step, ``base["h0"]`` is clipped to ``[-1.0, 1.0]``.
Writes ``OUT/rotated_290{1,2,3}.npz`` (keys same as original ``base`` plus
``read_map``, FP32/non-object dtypes) and ``OUT/metrics.json``.

All sibling ``experiments.*`` imports are lazy for mock testing.

CLI:
    python -m experiments.timing_fit \\
        --base DIR --predictive DIR --fit DIR --out NEW_DIR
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

EXPERIMENT_ID: str = "J641-timing-fit"
FAMILY: str = "visibility"
ARM: str = "normal"
EXPECTED_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)
TRAIN_SEEDS: Tuple[int, ...] = tuple(range(640000, 640032))
LEARNING_RATE: float = 3e-4
EPOCHS: int = 8
BATCH_SIZE: int = 64
FROZEN_W1_ROWS: int = 64
FROZEN_B1_LEN: int = 64
H0_CLIP: float = 1.0


def _get_timing_batch() -> Any:
    from experiments import timing_batch

    return timing_batch


def _get_joint_goal_memory() -> Any:
    from experiments import joint_goal_memory

    return joint_goal_memory


def _get_visibility_cell() -> Any:
    from experiments import visibility_cell

    return visibility_cell


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"Output directory exists and is not empty: {out_dir}"
            )


def _fit_seed_from_name(name: str) -> int:
    """Extract numeric seed suffix from policy name (e.g. ``rotated_2901`` -> ``2901``)."""
    suffix = str(name).rsplit("_", 1)[-1]
    return int(suffix)


def _validate_batch(
    batch: Mapping[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and coerce ``{obs, actions, valid}`` batch arrays."""
    obs = np.asarray(batch["obs"], dtype=np.float32)
    actions = np.asarray(batch["actions"], dtype=np.int32)
    valid = np.asarray(batch["valid"], dtype=bool)

    if obs.ndim != 3:
        raise ValueError(f"Expected obs ndim 3 [B, T, D], got {obs.shape}")
    if actions.shape != obs.shape[:2]:
        raise ValueError(
            f"Expected actions shape {obs.shape[:2]}, got {actions.shape}"
        )
    if valid.shape != obs.shape[:2]:
        raise ValueError(
            f"Expected valid shape {obs.shape[:2]}, got {valid.shape}"
        )
    if not np.all(np.isfinite(obs)):
        raise ValueError("Non-finite values in training batch obs")
    if int(valid.sum()) == 0:
        raise ValueError("Training batch has zero valid tokens")
    return obs, actions, valid


def _zero_frozen_base_grads(base_grads: Dict[str, jax.Array]) -> Dict[str, jax.Array]:
    """Zero gradients on ``w1[:64]`` and ``b1[:64]`` in ``base``."""
    out = dict(base_grads)
    if "w1" in out:
        w1_g = out["w1"]
        n = min(FROZEN_W1_ROWS, int(w1_g.shape[0]))
        out["w1"] = w1_g.at[:n].set(0.0)
    if "b1" in out:
        b1_g = out["b1"]
        n = min(FROZEN_B1_LEN, int(b1_g.shape[0]))
        out["b1"] = b1_g.at[:n].set(0.0)
    return out


def train_policy(
    bundle: Mapping[str, Any],
    batch: Mapping[str, Any],
    *,
    fit_seed: int,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
) -> Tuple[Dict[str, jax.Array], jax.Array, Dict[str, Any]]:
    """Fine-tune ``bundle['base']`` and ``bundle['read_map']`` on ``batch``.

    Returns ``(final_base, final_read_map, metrics)``.
    """
    cell = _get_visibility_cell()
    obs_np, act_np, valid_np = _validate_batch(batch)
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

    trainable = {"base": base_init, "read_map": read_map_init}
    optimizer = optax.adam(learning_rate=learning_rate)
    opt_state = optimizer.init(trainable)

    def _loss_fn(
        tr: Dict[str, Any],
        obs_b: jax.Array,
        act_b: jax.Array,
        valid_b: jax.Array,
    ) -> jax.Array:
        b_size = obs_b.shape[0]
        h0 = cell.initial_state(tr["base"], pred_params)
        init_state = jnp.broadcast_to(h0[None, :], (b_size, h0.shape[0]))

        def _scan_step(state: jax.Array, obs_t: jax.Array) -> Tuple[jax.Array, jax.Array]:
            step_out = cell.step(
                tr["base"],
                pred_params,
                target_params,
                tr["read_map"],
                obs_t,
                state,
                arm=ARM,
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
        grads = {
            "base": _zero_frozen_base_grads(grads["base"]),
            "read_map": grads["read_map"],
        }
        updates, new_o_state = optimizer.update(grads, o_state, tr)
        new_tr = optax.apply_updates(tr, updates)
        if "h0" in new_tr["base"]:
            new_base = dict(new_tr["base"])
            new_base["h0"] = jnp.clip(new_base["h0"], -H0_CLIP, H0_CLIP)
            new_tr = {"base": new_base, "read_map": new_tr["read_map"]}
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
    }
    return trainable["base"], trainable["read_map"], metrics


def _save_policy_npz(
    path: Path,
    base: Mapping[str, jax.Array],
    read_map: jax.Array,
) -> None:
    """Save ``base`` keys plus ``read_map`` as a non-object NPZ file."""
    payload: Dict[str, np.ndarray] = {}
    for k, v in base.items():
        if k == "read_map":
            raise ValueError("base dict unexpectedly contains 'read_map'")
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
    np.savez(path, **payload)


def run_timing_fit(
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
) -> Dict[str, Any]:
    """Run J641 joint supervised fine-tuning for all expected policies."""
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)

    tb = _get_timing_batch()
    jgm = _get_joint_goal_memory()

    batch = tb.build(seeds=seeds)
    out_path.mkdir(parents=True, exist_ok=True)

    policy_metrics: Dict[str, Any] = {}
    saved_paths: Dict[str, str] = {}

    for name in expected_names:
        name_str = str(name)
        fit_seed = _fit_seed_from_name(name_str)
        bundle = jgm.load_policy(
            base_dir, predictive_dir, fit_dir, FAMILY, name_str
        )
        trained_base, trained_rm, metrics = train_policy(
            bundle,
            batch,
            fit_seed=fit_seed,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
        )
        npz_path = out_path / f"{name_str}.npz"
        _save_policy_npz(npz_path, trained_base, trained_rm)
        policy_metrics[name_str] = metrics
        saved_paths[name_str] = str(npz_path)

    summary: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "family": FAMILY,
        "arm": ARM,
        "n_train_seeds": len(seeds),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "policies": policy_metrics,
        "paths": saved_paths,
    }
    metrics_path = out_path / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.timing_fit",
        description=f"{EXPERIMENT_ID} joint supervised fine-tuning.",
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--predictive", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)
    result = run_timing_fit(
        args.base,
        args.predictive,
        args.fit,
        out_dir=args.out,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
