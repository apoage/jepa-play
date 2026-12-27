"""J625-joint-live: Joint delayed-goal and memory evaluation for frozen policies.

Evaluates the frozen J611 (``family="live"``) or J621 (``family="visibility"``)
policy bundles on the memory benchmark with a late goal schedule and normal
``read_map``. Writes four JSONL files in a new output directory:
  - ``early.jsonl``: early goal encoder, ``arm="normal"`` step, normal ``read_map``
  - ``normal.jsonl``: late goal encoder, ``arm="normal"`` step, normal ``read_map``
  - ``reverse.jsonl``: late goal encoder, ``arm="reverse"`` step, normal ``read_map``
  - ``erased.jsonl``: late goal encoder, ``arm="erased"`` step, normal ``read_map``

Each record is the unchanged ``feedback_eval.run_memory_episode`` output with
``arm="feedback"`` (variant ``"feedback"``) and a fresh
``late_live.make_episode_encoder(goal_variant, delay)`` per episode.

All sibling ``experiments.*`` imports are lazy for mock testing.

CLI:
    python -m experiments.joint_goal_memory \\
        --base DIR --predictive DIR --fit DIR \\
        --family {live,visibility} --out NEW_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp

EXPERIMENT_ID: str = "J625-joint-live"
FAMILIES: Tuple[str, ...] = ("live", "visibility")
ARMS: Tuple[str, ...] = ("normal", "reverse", "erased")
EXPECTED_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)
TEST_SEEDS: Tuple[int, ...] = tuple(range(625000, 625016))
DELAYS: Tuple[int, ...] = (1, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
MEMORY_VARIANT: str = "feedback"

READ_MAP_SHAPES: Dict[str, Tuple[int, int]] = {
    "live": (7, 33),
    "visibility": (7, 66),
}
FULL_STATE_SIZES: Dict[str, int] = {
    "live": 144,
    "visibility": 145,
}
FILE_NAMES: Dict[str, str] = {
    "early": "early.jsonl",
    "normal": "normal.jsonl",
    "reverse": "reverse.jsonl",
    "erased": "erased.jsonl",
}



def _get_eval_module(family: str) -> Any:
    if family == "live":
        from experiments import live_prediction_eval

        return live_prediction_eval
    if family == "visibility":
        from experiments import visibility_eval

        return visibility_eval
    raise ValueError(f"Unknown family {family!r}; expected one of {FAMILIES}")


def _get_late_live() -> Any:
    from experiments import late_live

    return late_live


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
    full_state_size: int,
    read_map_shape: Tuple[int, int],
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


def load_policy(
    base: Path | str,
    predictive: Path | str,
    fit: Path | str,
    family: str,
    name: str,
) -> Dict[str, Any]:
    """Load the normal-map policy bundle for ``family`` and ``name``."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown family {family!r}; expected one of {FAMILIES}")
    eval_mod = _get_eval_module(family)
    name_str = str(name)
    full_state_size = FULL_STATE_SIZES[family]
    read_map_shape = READ_MAP_SHAPES[family]

    normal_maps = eval_mod.load_fit_read_maps(
        fit, kind="normal", expected_names=(name_str,)
    )
    bundle = eval_mod.load_policy_bundle(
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
        read_map_shape=read_map_shape,
    )


def make_step(
    family: str,
    arm: str,
) -> Callable[[Mapping[str, Any], jax.Array, jax.Array], Any]:
    """Return a step function for ``family`` and ``arm`` using existing eval loaders."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown family {family!r}; expected one of {FAMILIES}")
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")
    eval_mod = _get_eval_module(family)
    return eval_mod.make_arm_step(arm)


def run_joint_eval(
    base_dir: Path | str,
    predictive_dir: Path | str,
    fit_dir: Path | str,
    *,
    family: str,
    out_dir: Path | str,
    expected_names: Sequence[str] = EXPECTED_POLICIES,
    seeds: Iterable[int] = TEST_SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    modes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run early, normal, reverse, and erased joint goal+memory evaluations."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown family {family!r}; expected one of {FAMILIES}")

    out_path = Path(out_dir)
    _refuse_overwrite(out_path)

    ll = _get_late_live()
    fe = _get_feedback_eval()
    if modes is None:
        modes = _get_memory_world().MODES

    step_fns = {arm: make_step(family, arm) for arm in ARMS}
    bundles = {
        str(name): load_policy(base_dir, predictive_dir, fit_dir, family, str(name))
        for name in expected_names
    }

    seed_list = [int(s) for s in seeds]
    mode_list = [str(m) for m in modes]

    out_path.mkdir(parents=True, exist_ok=True)
    paths = {key: out_path / fname for key, fname in FILE_NAMES.items()}
    counts = {key: 0 for key in FILE_NAMES}

    schedule: Tuple[Tuple[str, str, str], ...] = (
        ("early", "early", "normal"),
        ("normal", "late", "normal"),
        ("reverse", "late", "reverse"),
        ("erased", "late", "erased"),
    )

    with jax.default_matmul_precision("highest"):
        with (
            paths["early"].open("x", encoding="utf-8") as f_early,
            paths["normal"].open("x", encoding="utf-8") as f_normal,
            paths["reverse"].open("x", encoding="utf-8") as f_reverse,
            paths["erased"].open("x", encoding="utf-8") as f_erased,
        ):
            handles = {
                "early": f_early,
                "normal": f_normal,
                "reverse": f_reverse,
                "erased": f_erased,
            }
            for name in expected_names:
                name_str = str(name)
                bundle = bundles[name_str]
                for seed in seed_list:
                    for delay in delays:
                        delay_i = int(delay)
                        for order in orders:
                            order_i = int(order)
                            for goal in goals:
                                goal_i = int(goal)
                                for mode in mode_list:
                                    for key, goal_variant, arm in schedule:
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
                                            params=bundle,
                                            step_fn=step_fns[arm],
                                            encode_fn=encode_fn,
                                        )
                                        handles[key].write(json.dumps(row) + "\n")
                                        counts[key] += 1

    return {
        "experiment_id": EXPERIMENT_ID,
        "family": family,
        "counts": counts,
        "paths": {k: str(v) for k, v in paths.items()},
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.joint_goal_memory",
        description=f"{EXPERIMENT_ID} joint delayed-goal and memory evaluation.",
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--predictive", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)
    result = run_joint_eval(
        args.base,
        args.predictive,
        args.fit,
        family=args.family,
        out_dir=args.out,
    )
    print(
        f"wrote {EXPERIMENT_ID} ({result['family']}) JSONL to {args.out}: "
        f"{result['counts']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
