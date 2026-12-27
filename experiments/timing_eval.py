"""J642-timing-eval: Closed-loop evaluation and independent scoring for timing_fit.

Evaluates jointly fine-tuned visibility policies (base + read_map, frozen JEPA)
against their unmodified J621 initial checkpoints across both early and late
goal schedules.

Writes six JSONL files and ``scores.json`` into a new output directory:
  - ``early.jsonl``: trained policy, early goal encoder, ``arm="normal"``
  - ``normal.jsonl``: trained policy, late goal encoder, ``arm="normal"``
  - ``reverse.jsonl``: trained policy, late goal encoder, ``arm="reverse"``
  - ``erased.jsonl``: trained policy, late goal encoder, ``arm="erased"``
  - ``untrained.jsonl``: original J621 policy, late goal encoder, ``arm="normal"``
  - ``untrained_early.jsonl``: original J621 policy, early goal encoder, ``arm="normal"``

All sibling ``experiments.*`` imports are lazy for mock testing.

CLI:
    python -m experiments.timing_eval \\
        --base DIR --predictive DIR --fit DIR --trained DIR --out NEW_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

EXPERIMENT_ID: str = "J642-timing-eval"
FAMILY: str = "visibility"
ARMS: Tuple[str, ...] = ("normal", "reverse", "erased")
EXPECTED_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)
EVAL_SEEDS: Tuple[int, ...] = tuple(range(642000, 642016))
DELAYS: Tuple[int, ...] = (1, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
MEMORY_VARIANT: str = "feedback"

READ_MAP_KEY: str = "read_map"
READ_MAP_SHAPE: Tuple[int, int] = (7, 66)
FULL_STATE_SIZE: int = 145

EARLY_MIN: float = 0.99
MIN_GROUP_MARGIN_VS_UNTRAINED: int = 15

FILE_NAMES: Dict[str, str] = {
    "early": "early.jsonl",
    "normal": "normal.jsonl",
    "reverse": "reverse.jsonl",
    "erased": "erased.jsonl",
    "untrained": "untrained.jsonl",
    "untrained_early": "untrained_early.jsonl",
}
SCORES_FILE: str = "scores.json"

SCHEDULE: Tuple[Tuple[str, str, str, str], ...] = (
    ("early", "trained", "early", "normal"),
    ("normal", "trained", "late", "normal"),
    ("reverse", "trained", "late", "reverse"),
    ("erased", "trained", "late", "erased"),
    ("untrained", "orig", "late", "normal"),
    ("untrained_early", "orig", "early", "normal"),
)


def _get_joint_goal_memory() -> Any:
    from experiments import joint_goal_memory

    return joint_goal_memory


def _get_joint_goal_score() -> Any:
    from experiments import joint_goal_score

    return joint_goal_score


def _get_feedback_eval() -> Any:
    from experiments import feedback_eval

    return feedback_eval


def _get_late_live() -> Any:
    from experiments import late_live

    return late_live


def _get_memory_world() -> Any:
    from experiments import memory_world

    return memory_world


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


def load_trained_bundle(
    trained_dir: Path | str,
    name: str,
    original_bundle: Mapping[str, Any],
    *,
    full_state_size: int = FULL_STATE_SIZE,
    read_map_shape: Tuple[int, int] = READ_MAP_SHAPE,
) -> Dict[str, Any]:
    """Load and validate a trained ``base + read_map`` checkpoint NPZ.

    Validates exact keys, shapes, FP32 dtype (no object dtype), finiteness,
    and recomputes ``h0`` via ``visibility_cell.initial_state``.
    """
    npz_path = Path(trained_dir) / f"{name}.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing trained checkpoint: {npz_path}")

    orig_base = original_bundle["base"]
    expected_base_keys = sorted(orig_base.keys())
    expected_keys = sorted(expected_base_keys + [READ_MAP_KEY])

    with np.load(npz_path, allow_pickle=False) as data:
        actual_keys = sorted(data.files)
        if actual_keys != expected_keys:
            raise ValueError(
                f"Key mismatch in {npz_path}: expected {expected_keys}, got {actual_keys}"
            )

        new_base: Dict[str, jax.Array] = {}
        for k in expected_base_keys:
            arr = np.asarray(data[k])
            if arr.dtype == object:
                raise ValueError(f"Object dtype disallowed for {k!r} in {npz_path}")
            if arr.dtype != np.float32:
                raise ValueError(
                    f"Expected float32 for {k!r} in {npz_path}, got {arr.dtype}"
                )
            exp_shape = tuple(np.asarray(orig_base[k]).shape)
            if arr.shape != exp_shape:
                raise ValueError(
                    f"Shape mismatch for {k!r} in {npz_path}: "
                    f"expected {exp_shape}, got {arr.shape}"
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite values in {k!r} from {npz_path}")
            if k in ("w1", "b1") and not np.array_equal(arr[:64], np.asarray(orig_base[k])[:64]):
                raise ValueError(f"Frozen alignment rows changed in {k}")
            new_base[k] = jnp.asarray(arr, dtype=jnp.float32)

        rm_arr = np.asarray(data[READ_MAP_KEY])
        if rm_arr.dtype == object:
            raise ValueError(
                f"Object dtype disallowed for {READ_MAP_KEY!r} in {npz_path}"
            )
        if rm_arr.dtype != np.float32:
            raise ValueError(
                f"Expected float32 for {READ_MAP_KEY!r} in {npz_path}, got {rm_arr.dtype}"
            )
        if rm_arr.shape != read_map_shape:
            raise ValueError(
                f"Expected shape {read_map_shape} for {READ_MAP_KEY!r} in {npz_path}, "
                f"got {rm_arr.shape}"
            )
        if not np.all(np.isfinite(rm_arr)):
            raise ValueError(f"Non-finite values in {READ_MAP_KEY!r} from {npz_path}")
        new_read_map = jnp.asarray(rm_arr, dtype=jnp.float32)

    cell_mod = _get_visibility_cell()
    h0 = jnp.asarray(
        cell_mod.initial_state(new_base, original_bundle["params"]),
        dtype=jnp.float32,
    )
    if h0.shape != (full_state_size,):
        raise ValueError(
            f"Expected recomputed h0 shape ({full_state_size},) for {name!r}, got {h0.shape}"
        )
    if not bool(jnp.all(jnp.isfinite(h0))):
        raise ValueError(f"Non-finite recomputed h0 for {name!r}")

    return {
        "h0": h0,
        "base": new_base,
        "params": original_bundle["params"],
        "target": original_bundle["target"],
        "read_map": new_read_map,
    }


def score(
    root: Path | str,
    *,
    expected_policies: Sequence[str] = EXPECTED_POLICIES,
    seeds: Sequence[int] = EVAL_SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    modes: Optional[Sequence[str]] = None,
    variant: str = MEMORY_VARIANT,
    early_min: float = EARLY_MIN,
    min_group_margin_vs_untrained: int = MIN_GROUP_MARGIN_VS_UNTRAINED,
    replay_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Independently score all six JSONL files under ``root``.

    Calls ``joint_goal_score.score_joint_goal`` twice:
      1. ``(early, normal, reverse, erased)`` for trained vs late controls.
      2. ``(untrained_early, normal, untrained, erased)`` for trained vs untrained late.
    Also checks the early-goal gate (>=99% overall and per mode, zero early
    unsupported, invalid, timeouts, and complete reads) using replay summaries.
    """
    jgs = _get_joint_goal_score()
    root_path = Path(root)
    mode_list = tuple(modes) if modes is not None else jgs.JOINT_MODES

    rows: Dict[str, Any] = {
        key: jgs._load_jsonl(root_path / fname) for key, fname in FILE_NAMES.items()
    }

    trained_vs_controls = jgs.score_joint_goal(
        rows["early"],
        rows["normal"],
        rows["reverse"],
        rows["erased"],
        expected_policies=expected_policies,
        seeds=seeds,
        delays=delays,
        orders=orders,
        goals=goals,
        modes=mode_list,
        variant=variant,
        replay_fn=replay_fn,
    )

    trained_vs_untrained = jgs.score_joint_goal(
        rows["untrained_early"],
        rows["normal"],
        rows["untrained"],
        rows["erased"],
        expected_policies=expected_policies,
        seeds=seeds,
        delays=delays,
        orders=orders,
        goals=goals,
        modes=mode_list,
        variant=variant,
        min_group_margin_vs_control=min_group_margin_vs_untrained,
        replay_fn=replay_fn,
    )

    early_gates: Dict[str, Dict[str, bool]] = {}
    all_early_ok = True
    for policy in sorted(expected_policies):
        early_p = trained_vs_controls["policies"][policy]["conditions"]["early"]
        early_overall = early_p["overall"]
        gates = {
            "early_overall_min_ok": early_overall["success_rate"] >= early_min,
            "early_per_mode_min_ok": all(
                early_p["by_mode"][m]["success_rate"] >= early_min for m in mode_list
            ),
            "early_no_unsupported": early_overall["unsupported"] == 0,
            "early_no_invalid": early_overall["invalid"] == 0,
            "early_no_timeouts": early_overall["timeouts"] == 0,
            "early_no_complete_reads": early_p["complete_reads"] == 0,
        }
        gates["early_pass"] = all(gates.values())
        if not gates["early_pass"]:
            all_early_ok = False
        early_gates[policy] = gates

    overall_pass = bool(
        trained_vs_controls["overall_pass"]
        and trained_vs_untrained["overall_pass"]
        and all_early_ok
    )

    return {
        "experiment_id": EXPERIMENT_ID,
        "trained_vs_controls": trained_vs_controls,
        "trained_vs_untrained": trained_vs_untrained,
        "early_gates": early_gates,
        "overall_pass": overall_pass,
    }


def run_eval(
    base_dir: Path | str,
    predictive_dir: Path | str,
    fit_dir: Path | str,
    trained_dir: Path | str,
    *,
    out_dir: Path | str,
    expected_names: Sequence[str] = EXPECTED_POLICIES,
    seeds: Iterable[int] = EVAL_SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    modes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run all six timing evaluation schedules, write JSONLs and ``scores.json``."""
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)

    jgm = _get_joint_goal_memory()
    ll = _get_late_live()
    fe = _get_feedback_eval()
    if modes is None:
        modes = _get_memory_world().MODES

    step_fns = {arm: jgm.make_step(FAMILY, arm) for arm in ARMS}
    orig_bundles: Dict[str, Dict[str, Any]] = {}
    trained_bundles: Dict[str, Dict[str, Any]] = {}
    for name in expected_names:
        name_str = str(name)
        orig = jgm.load_policy(base_dir, predictive_dir, fit_dir, FAMILY, name_str)
        orig_bundles[name_str] = orig
        trained_bundles[name_str] = load_trained_bundle(trained_dir, name_str, orig)

    seed_list = [int(s) for s in seeds]
    mode_list = [str(m) for m in modes]

    out_path.mkdir(parents=True, exist_ok=True)
    paths = {key: out_path / fname for key, fname in FILE_NAMES.items()}
    counts = {key: 0 for key in FILE_NAMES}

    bundle_sets = {"orig": orig_bundles, "trained": trained_bundles}

    with jax.default_matmul_precision("highest"):
        handles = {
            key: paths[key].open("x", encoding="utf-8") for key in FILE_NAMES
        }
        try:
            for name in expected_names:
                name_str = str(name)
                for seed in seed_list:
                    for delay in delays:
                        delay_i = int(delay)
                        for order in orders:
                            order_i = int(order)
                            for goal in goals:
                                goal_i = int(goal)
                                for mode in mode_list:
                                    for key, which_bundle, goal_variant, arm in SCHEDULE:
                                        encode_fn = ll.make_episode_encoder(
                                            goal_variant, delay_i
                                        )
                                        row = fe.run_memory_episode(
                                            policy_name=name_str,
                                            arm=MEMORY_VARIANT,
                                            seed=seed,
                                            delay=delay_i,
                                            order=order_i,
                                            goal=goal_i,
                                            mode=mode,
                                            params=bundle_sets[which_bundle][name_str],
                                            step_fn=step_fns[arm],
                                            encode_fn=encode_fn,
                                        )
                                        handles[key].write(json.dumps(row) + "\n")
                                        counts[key] += 1
        finally:
            for fh in handles.values():
                fh.close()

    scores = score(
        out_path,
        expected_policies=expected_names,
        seeds=seed_list,
        delays=delays,
        orders=orders,
        goals=goals,
        modes=mode_list,
    )
    scores_path = out_path / SCORES_FILE
    scores_path.write_text(
        json.dumps(scores, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    return {
        "experiment_id": EXPERIMENT_ID,
        "counts": counts,
        "paths": {k: str(v) for k, v in paths.items()},
        "scores_path": str(scores_path),
        "scores": scores,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.timing_eval",
        description=f"{EXPERIMENT_ID} closed-loop timing evaluation.",
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--predictive", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)
    result = run_eval(
        args.base,
        args.predictive,
        args.fit,
        args.trained,
        out_dir=args.out,
    )
    print(
        f"wrote {EXPERIMENT_ID} outputs to {args.out}: "
        f"{result['counts']}; overall_pass={result['scores']['overall_pass']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
