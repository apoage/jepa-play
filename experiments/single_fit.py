"""J746-single-fit: Compare pulse-only vs mixed-signal single learned exposure gate.

Fits two 65-param FP32 ``gate`` vectors on the frozen ``rotated_2902`` wide
compact controller using identical optimization budgets:
  - ``mixed``: original early+late timing batch concatenated with
    ``signal_batch.transform_mixed_timing_batch``.
  - ``pulse``: ``register_fit.transform_timing_batch`` tiled twice to match
    the mixed arm row count (28,672 for 128 seeds).

Both arms call ``register_fit.fit_gate`` unmodified with Adam ``lr=0.01``,
4 epochs, batch size 64, and ``fit_seed=2902``. The frozen compact bundle
digest (``checkpoint_panel.numeric_tree_digest``) is asserted unchanged before
and after each arm.

All sibling ``experiments.*`` imports are lazy for mock testing.

CLI:
    python -m experiments.single_fit INPUT OUT
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import jax
import numpy as np

EXPERIMENT_ID: str = "J746-single-fit"
POLICY_NAME: str = "rotated_2902"
FIT_SEED: int = 2902
TRAIN_SEEDS: Tuple[int, ...] = tuple(range(640000, 640128))
ARMS: Tuple[str, ...] = ("mixed", "pulse")
GATE_SHAPE: Tuple[int, ...] = (65,)
GATE_KEY: str = "gate"
EPOCHS: int = 4
BATCH_SIZE: int = 64
LEARNING_RATE: float = 0.01
EXPECTED_PULSE_TILED_ROWS: int = 28672


def _get_visible_bridge() -> Any:
    from experiments import visible_bridge

    return visible_bridge


def _get_timing_batch() -> Any:
    from experiments import timing_batch

    return timing_batch


def _get_timing_fit() -> Any:
    from experiments import timing_fit

    return timing_fit


def _get_signal_batch() -> Any:
    from experiments import signal_batch

    return signal_batch


def _get_register_fit() -> Any:
    from experiments import register_fit

    return register_fit


def _get_goal_register() -> Any:
    from experiments import goal_register

    return goal_register


def _get_checkpoint_panel() -> Any:
    from experiments import checkpoint_panel

    return checkpoint_panel


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"Output directory exists and is not empty: {out_dir}"
            )


def _require_gpu() -> str:
    """Assert that JAX is running on a GPU device and return a device label."""
    backend = str(jax.default_backend())
    devices = list(jax.devices())
    if backend != "gpu" or not any(getattr(d, "platform", "") == "gpu" for d in devices):
        raise RuntimeError(
            f"{EXPERIMENT_ID} requires a GPU device; got backend={backend!r}, "
            f"devices={[str(d) for d in devices]!r}"
        )
    return str(devices[0])


def assemble_mixed_arm(
    raw_obs: np.ndarray,
    raw_act: np.ndarray,
    raw_val: np.ndarray,
    *,
    n_seeds: int,
    signal_batch: Any = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble mixed-signal batch: original early+late plus mixed retain+revise."""
    sb = _get_signal_batch() if signal_batch is None else signal_batch
    mixed_obs, mixed_act, mixed_val = sb.transform_mixed_timing_batch(
        raw_obs, raw_act, raw_val, n_seeds=int(n_seeds)
    )
    if raw_obs.shape[0] != mixed_obs.shape[0]:
        raise ValueError(
            f"Original batch rows {raw_obs.shape[0]} != mixed batch rows {mixed_obs.shape[0]}"
        )
    obs = np.concatenate([raw_obs, mixed_obs], axis=0)
    actions = np.concatenate([raw_act, mixed_act], axis=0)
    valid = np.concatenate([raw_val, mixed_val], axis=0)
    return obs, actions, valid


def assemble_pulse_arm(
    raw_obs: np.ndarray,
    raw_act: np.ndarray,
    raw_val: np.ndarray,
    *,
    n_seeds: int,
    register_fit: Any = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble pulse-only batch: transform_timing_batch rows tiled twice."""
    rf = _get_register_fit() if register_fit is None else register_fit
    p_obs, p_act, p_val = rf.transform_timing_batch(
        raw_obs, raw_act, raw_val, n_seeds=int(n_seeds)
    )
    obs = np.concatenate([p_obs, p_obs], axis=0)
    actions = np.concatenate([p_act, p_act], axis=0)
    valid = np.concatenate([p_val, p_val], axis=0)
    return obs, actions, valid


def _save_gate_npz(path: Path, gate: Any) -> np.ndarray:
    arr = np.asarray(gate, dtype=np.float32)
    if arr.shape != GATE_SHAPE or arr.dtype != np.float32 or not np.all(np.isfinite(arr)):
        raise ValueError(
            f"Invalid gate array for saving: shape={arr.shape}, dtype={arr.dtype}"
        )
    np.savez(path, **{GATE_KEY: arr})
    return arr


def _resolve_input_dirs(input_dir: Path) -> Dict[str, Path]:
    dirs = {
        "base": input_dir / "base",
        "pred": input_dir / "pred",
        "read": input_dir / "read",
        "compact": input_dir / "compact",
        "trained": input_dir / "trained",
    }
    for key, path in dirs.items():
        if not path.is_dir():
            raise FileNotFoundError(
                f"Missing required input directory {key!r}: {path}"
            )
    return dirs


def run_single_fit(
    input_dir: Path | str,
    out_dir: Path | str,
    *,
    policy_name: str = POLICY_NAME,
    fit_seed: int = FIT_SEED,
    seeds: Sequence[int] = TRAIN_SEEDS,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    device_label: Optional[str] = None,
) -> Dict[str, Any]:
    """Fit both ``mixed`` and ``pulse`` gates on the frozen compact bundle."""
    in_path = Path(input_dir)
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)
    dirs = _resolve_input_dirs(in_path)

    tb = _get_timing_batch()
    tf = _get_timing_fit()
    vb = _get_visible_bridge()
    rf = _get_register_fit()
    gr = _get_goal_register()
    sb = _get_signal_batch()
    cp = _get_checkpoint_panel()

    seed_tuple = tuple(int(s) for s in seeds)
    n_seeds = len(seed_tuple)
    raw_batch = tb.build(seeds=seed_tuple)
    raw_obs, raw_act, raw_val = tf._validate_batch(raw_batch)

    arm_batches = {
        "mixed": assemble_mixed_arm(
            raw_obs, raw_act, raw_val, n_seeds=n_seeds, signal_batch=sb
        ),
        "pulse": assemble_pulse_arm(
            raw_obs, raw_act, raw_val, n_seeds=n_seeds, register_fit=rf
        ),
    }

    bundle = vb.load_bundle(
        dirs["base"],
        dirs["pred"],
        dirs["read"],
        dirs["compact"],
        dirs["trained"],
        str(policy_name),
    )
    input_digest = cp.numeric_tree_digest(bundle)

    if device_label is None:
        devices = list(jax.devices())
        device_label = str(devices[0]) if devices else str(jax.default_backend())

    out_path.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {}

    for arm in ARMS:
        obs_np, act_np, val_np = arm_batches[arm]
        digest_before = cp.numeric_tree_digest(bundle)
        if digest_before != input_digest:
            raise RuntimeError(
                f"Compact bundle digest changed before arm {arm!r}: "
                f"{digest_before} != {input_digest}"
            )

        gate, fit_metrics = rf.fit_gate(
            bundle,
            obs_np,
            act_np,
            val_np,
            fit_seed=int(fit_seed),
            epochs=int(epochs),
            batch_size=int(batch_size),
            learning_rate=float(learning_rate),
            goal_register=gr,
        )

        digest_after = cp.numeric_tree_digest(bundle)
        if digest_after != digest_before:
            raise RuntimeError(
                f"Compact bundle digest drifted during arm {arm!r}: "
                f"{digest_after} != {digest_before}"
            )

        npz_path = out_path / f"{arm}.npz"
        _save_gate_npz(npz_path, gate)

        arm_metrics: Dict[str, Any] = {
            "experiment_id": EXPERIMENT_ID,
            "arm": arm,
            "policy": str(policy_name),
            "fit_seed": int(fit_seed),
            "n_seeds": int(n_seeds),
            "seed_start": int(seed_tuple[0]) if seed_tuple else None,
            "seed_end": int(seed_tuple[-1]) if seed_tuple else None,
            "n_examples": int(obs_np.shape[0]),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "learning_rate": float(learning_rate),
            "steps": int(fit_metrics["total_steps"]),
            "device": str(device_label),
            "input_digest": input_digest,
            "digest_after": digest_after,
            "gate_path": str(npz_path),
            "fit": fit_metrics,
        }
        json_path = out_path / f"{arm}.json"
        json_path.write_text(
            json.dumps(arm_metrics, indent=2) + "\n", encoding="utf-8"
        )
        results[arm] = arm_metrics

    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.single_fit",
        description=f"{EXPERIMENT_ID} pulse-only vs mixed-signal gate fit.",
    )
    parser.add_argument("input", type=Path, help="Input directory with base/pred/read/compact/trained.")
    parser.add_argument("out", type=Path, help="Exclusive new output directory.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)
    device_label = _require_gpu()
    result = run_single_fit(
        args.input,
        args.out,
        device_label=device_label,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
