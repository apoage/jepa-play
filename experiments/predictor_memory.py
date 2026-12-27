"""J617-memory-run: Frozen J611 policy evaluation on the J293 memory benchmark.

Evaluates the SAME frozen J611 policy bundles (``rotated_2901..2903``) with
``arm="normal"`` step under FP32 ``jax.default_matmul_precision("highest")``
and previous-action feedback (``feedback_batch.encode`` with ``arm="feedback"``)
via ``feedback_eval.run_memory_episode`` across all seven ``memory_world.MODES``.

Compares two controls from the same base/predictive bundle:
  - ``normal.jsonl``: fitted normal ``read_map``
  - ``zero.jsonl``: ``read_map`` set to zeros only

All sibling ``experiments.*`` imports are lazy for mock testing.

CLI:
    python -m experiments.predictor_memory --base DIR --predictive DIR --fit DIR --out NEW_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

EXPERIMENT_ID: str = "J617-memory-run"
EXPECTED_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)
TEST_SEEDS: Tuple[int, ...] = tuple(range(617000, 617016))
DELAYS: Tuple[int, ...] = (1, 2, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
READ_MAP_SHAPE: Tuple[int, int] = (7, 33)
FULL_STATE_SIZE: int = 144


def _get_live_prediction_eval() -> Any:
    from experiments import live_prediction_eval

    return live_prediction_eval


def _get_feedback_batch() -> Any:
    from experiments import feedback_batch

    return feedback_batch


def _get_feedback_eval() -> Any:
    from experiments import feedback_eval

    return feedback_eval


def _get_memory_world() -> Any:
    from experiments import memory_world

    return memory_world


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"Output directory exists and is not empty: {out_dir}"
            )


def _validate_bundle(
    bundle: Mapping[str, Any],
    name: str,
    *,
    full_state_size: int = FULL_STATE_SIZE,
    read_map_shape: Tuple[int, int] = READ_MAP_SHAPE,
) -> Dict[str, Any]:
    h0 = jnp.asarray(bundle["h0"], dtype=jnp.float32)
    if h0.shape != (full_state_size,):
        raise ValueError(
            f"Expected h0 shape ({full_state_size},) for {name!r}, got {h0.shape}"
        )
    if not bool(jnp.all(jnp.isfinite(h0))):
        raise ValueError(f"Non-finite values in h0 for {name!r}")

    read_map = jnp.asarray(bundle["read_map"], dtype=jnp.float32)
    if read_map.shape != read_map_shape:
        raise ValueError(
            f"Expected read_map shape {read_map_shape} for {name!r}, got {read_map.shape}"
        )
    if not bool(jnp.all(jnp.isfinite(read_map))):
        raise ValueError(f"Non-finite values in read_map for {name!r}")

    validated = dict(bundle)
    validated["h0"] = h0
    validated["read_map"] = read_map
    return validated


def load_bundle(
    base: Path | str,
    predictive: Path | str,
    fit: Path | str,
    name: str,
    *,
    full_state_size: int = FULL_STATE_SIZE,
) -> Dict[str, Any]:
    """Load the normal policy bundle for ``name`` (reusable by sample lane)."""
    lpe = _get_live_prediction_eval()
    name_str = str(name)
    normal_maps = lpe.load_fit_read_maps(
        fit, kind="normal", expected_names=(name_str,)
    )
    bundle = lpe.load_policy_bundle(
        base,
        predictive,
        name_str,
        normal_maps[name_str],
        full_state_size=full_state_size,
    )
    return _validate_bundle(
        bundle,
        name_str,
        full_state_size=full_state_size,
        read_map_shape=READ_MAP_SHAPE,
    )


def make_zero_control(bundle: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a shallow copy of ``bundle`` with only ``read_map`` set to zeros."""
    zero_bundle = dict(bundle)
    zero_bundle["read_map"] = jnp.zeros_like(
        jnp.asarray(bundle["read_map"], dtype=jnp.float32)
    )
    return zero_bundle


def run_memory_eval(
    base_dir: Path | str,
    predictive_dir: Path | str,
    fit_dir: Path | str,
    *,
    out_dir: Path | str,
    expected_names: Sequence[str] = EXPECTED_POLICIES,
    seeds: Iterable[int] = TEST_SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    modes: Optional[Sequence[str]] = None,
    step_fn: Optional[
        Callable[[Mapping[str, Any], jax.Array, jax.Array], Any]
    ] = None,
    encode_fn: Optional[
        Callable[[np.ndarray, Optional[int], str], np.ndarray]
    ] = None,
    full_state_size: int = FULL_STATE_SIZE,
) -> Dict[str, Any]:
    """Run normal and zero-map memory evaluations and write JSONL outputs."""
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)

    lpe = _get_live_prediction_eval()
    fb = _get_feedback_batch()
    fe = _get_feedback_eval()
    if modes is None:
        modes = _get_memory_world().MODES

    if step_fn is None:
        step_fn = lpe.make_arm_step("normal")
    if encode_fn is None:
        encode_fn = fb.encode

    normal_bundles: Dict[str, Dict[str, Any]] = {}
    zero_bundles: Dict[str, Dict[str, Any]] = {}
    for name in expected_names:
        name_str = str(name)
        bundle = load_bundle(
            base_dir,
            predictive_dir,
            fit_dir,
            name_str,
            full_state_size=full_state_size,
        )
        normal_bundles[name_str] = bundle
        zero_bundles[name_str] = make_zero_control(bundle)

    seed_list = [int(s) for s in seeds]
    mode_list = [str(m) for m in modes]

    out_path.mkdir(parents=True, exist_ok=True)
    normal_path = out_path / "normal.jsonl"
    zero_path = out_path / "zero.jsonl"

    normal_count = 0
    zero_count = 0

    with jax.default_matmul_precision("highest"):
        with (
            normal_path.open("x", encoding="utf-8") as f_normal,
            zero_path.open("x", encoding="utf-8") as f_zero,
        ):
            for name in expected_names:
                name_str = str(name)
                n_bundle = normal_bundles[name_str]
                z_bundle = zero_bundles[name_str]
                for seed in seed_list:
                    for delay in delays:
                        for order in orders:
                            for goal in goals:
                                for mode in mode_list:
                                    n_row = fe.run_memory_episode(
                                        policy_name=name_str,
                                        arm="feedback",
                                        seed=int(seed),
                                        delay=int(delay),
                                        order=int(order),
                                        goal=int(goal),
                                        mode=mode,
                                        params=n_bundle,
                                        step_fn=step_fn,
                                        encode_fn=encode_fn,
                                    )
                                    f_normal.write(json.dumps(n_row) + "\n")
                                    normal_count += 1

                                    z_row = fe.run_memory_episode(
                                        policy_name=name_str,
                                        arm="feedback",
                                        seed=int(seed),
                                        delay=int(delay),
                                        order=int(order),
                                        goal=int(goal),
                                        mode=mode,
                                        params=z_bundle,
                                        step_fn=step_fn,
                                        encode_fn=encode_fn,
                                    )
                                    f_zero.write(json.dumps(z_row) + "\n")
                                    zero_count += 1

    return {
        "normal_rows": normal_count,
        "zero_rows": zero_count,
        "normal_path": str(normal_path),
        "zero_path": str(zero_path),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.predictor_memory",
        description=f"{EXPERIMENT_ID} frozen J611 policy memory evaluation.",
    )
    parser.add_argument(
        "--base",
        type=Path,
        required=True,
        help="Directory containing rotated_2901.npz through rotated_2903.npz.",
    )
    parser.add_argument(
        "--predictive",
        type=Path,
        required=True,
        help="Directory containing jepa/{11,12,13}.npz checkpoints.",
    )
    parser.add_argument(
        "--fit",
        type=Path,
        required=True,
        help="Fit directory containing normal/ rotated_2901..2903.npz.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory for normal.jsonl and zero.jsonl.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)
    result = run_memory_eval(
        args.base,
        args.predictive,
        args.fit,
        out_dir=args.out,
    )
    print(
        f"wrote predictor_memory JSONL to {args.out}: "
        f"normal={result['normal_rows']}, zero={result['zero_rows']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
