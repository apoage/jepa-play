"""J701-one-checkpoint: Reusable CPU CLI for running one frozen checkpoint on J695 + J691.

Evaluates a single frozen model bundle (``flagship``, ``compact``, ``register``,
``protected``, ``shadow``, ``reset``, ``hold``, ``dual``, or ``cold``)
loaded ONCE on:
  1. J695 flagship replay panel (``experiments.flagship_replay.run_replay``)
  2. J691 transient goal-pulse correction panel (6 conditions, ``offline_complete``)
     via ``feedback_eval.run_memory_episode`` and ``goal_pulse.make_episode_encoder``,
     scored by ``pulse_score.score`` with ``expected_policies=(label,)``.

Verifies a stable SHA-256 digest over all numeric leaves (including dtype, shape,
and canonical leaf names) before and after both panels. Reports stored numeric
entries (including inert slots), expected active counts, and recurrent width
without mislabeling. Does not promote models from DEV results.
"""

from __future__ import annotations

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import jax
import numpy as np

from demos import flagship
from experiments import flagship_replay, goal_pulse, pulse_score

EXPERIMENT_ID: str = "J701-one-checkpoint"
VALID_MODELS: Tuple[str, ...] = (
    "flagship",
    "compact",
    "register",
    "protected",
    "shadow",
    "reset",
    "hold",
    "dual",
    "cold",
    "routed",
    "erased_route",
    "constant_route",
)
DEFAULT_SEEDS: Tuple[int, ...] = (11,)

EXPECTED_ACTIVE_PARAMS: Dict[str, int] = {
    "flagship": 15727,
    "compact": 36539,
    "register": 36604,
    "protected": 36604,
    "shadow": 36539,
    "reset": 36539,
    "hold": 36539,
    "dual": 36604,
    "cold": 36604,
    "routed": 36609,
    "erased_route": 36609,
    "constant_route": 36609,
}
EXPECTED_STATE_WIDTH: Dict[str, int] = {
    "flagship": 32,
    "compact": 71,
    "register": 103,
    "protected": 103,
    "shadow": 174,
    "reset": 174,
    "hold": 174,
    "dual": 175,
    "cold": 175,
    "routed": 175,
    "erased_route": 175,
    "constant_route": 175,
}
ROUTE_ARM_BY_MODEL: Dict[str, str] = {
    "routed": "learned",
    "erased_route": "erased",
    "constant_route": "constant",
}


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"Output directory exists and is not empty: {out_dir}"
            )


def _iter_numeric_leaves(obj: Any, prefix: str = "") -> list[Tuple[str, np.ndarray]]:
    """Collect sorted ``(canonical_name, ndarray)`` pairs for all numeric leaves."""
    leaves: list[Tuple[str, np.ndarray]] = []
    if isinstance(obj, Mapping):
        for key in sorted(obj.keys(), key=str):
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            leaves.extend(_iter_numeric_leaves(obj[key], child_prefix))
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            child_prefix = f"{prefix}[{idx}]"
            leaves.extend(_iter_numeric_leaves(item, child_prefix))
    elif isinstance(obj, (np.ndarray, jax.Array)):
        arr = np.asarray(obj)
        if np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_):
            leaves.append((prefix, arr))
    return leaves


def numeric_tree_digest(tree: Any) -> str:
    """Compute a stable SHA-256 digest over numeric leaves (name, dtype, shape, bytes)."""
    h = hashlib.sha256()
    for name, arr in _iter_numeric_leaves(tree):
        h.update(name.encode("utf-8"))
        h.update(b"\x00")
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(b"\x00")
        h.update(str(tuple(int(d) for d in arr.shape)).encode("utf-8"))
        h.update(b"\x00")
        h.update(np.ascontiguousarray(arr).tobytes())
        h.update(b"\x01")
    return h.hexdigest()


def count_stored_entries(tree: Any) -> int:
    """Count all stored numeric scalar entries across a nested parameter tree."""
    return int(sum(int(arr.size) for _, arr in _iter_numeric_leaves(tree)))


def _make_renderer(state_width: int) -> Callable[[np.ndarray], np.ndarray]:
    """Build an explicit matching LatentVisualRenderer callable."""
    from jepa_play.expression import LatentVisualRenderer

    return LatentVisualRenderer(latent_dim=int(state_width)).render


def _load_gate(register_path: Path) -> np.ndarray:
    """Load the FP32 gate vector from a ``.npy`` or ``.npz`` path."""
    path = Path(register_path)
    if path.suffix == ".npy":
        return np.asarray(np.load(path), dtype=np.float32)
    if path.suffix == ".npz":
        with np.load(path) as data:
            if "gate" not in data:
                raise KeyError(f"Expected 'gate' array in {path}, found {list(data.keys())}")
            return np.asarray(data["gate"], dtype=np.float32)
    raise FileNotFoundError(f"Could not load gate vector from {register_path}")


def _load_router(router_path: Path) -> np.ndarray:
    """Load the FP32 router vector from an ``.npz`` path under key ``router``."""
    path = Path(router_path)
    if path.suffix == ".npz":
        with np.load(path) as data:
            if "router" not in data:
                raise KeyError(
                    f"Expected 'router' array in {path}, found {list(data.keys())}"
                )
            return np.asarray(data["router"], dtype=np.float32)
    raise FileNotFoundError(f"Could not load router weights from {router_path}")


def _load_model(
    args: argparse.Namespace,
) -> Tuple[Mapping[str, Any], Callable[..., Any], str]:
    """Load one frozen bundle ONCE and return ``(params, step_fn, checkpoint_label)``."""
    model = str(args.model)
    if model == "flagship":
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required for --model flagship")
        from experiments import answer_skip

        params = flagship.load_checkpoint(args.checkpoint)
        step_fn = jax.jit(partial(answer_skip.step, variant="aligned"))
        return params, step_fn, str(flagship.POLICY_NAME)

    if model in (
        "compact",
        "register",
        "protected",
        "shadow",
        "reset",
        "hold",
        "dual",
        "cold",
        "routed",
        "erased_route",
        "constant_route",
    ):
        missing = [
            flag
            for flag in ("base", "predictive", "fit", "compact", "trained", "name")
            if getattr(args, flag, None) is None
        ]
        if missing:
            raise ValueError(f"Missing required arguments for --model {model}: {missing}")
        from experiments import visible_bridge

        bundle = visible_bridge.load_bundle(
            args.base,
            args.predictive,
            args.fit,
            args.compact,
            args.trained,
            str(args.name),
        )
        if model == "compact":
            step_fn = jax.jit(lambda b, obs, st: visible_bridge.step(b, obs, st, arm="zero"))
            return bundle, step_fn, str(args.name)

        if model in ("shadow", "reset", "hold"):
            from experiments import shadow_memory

            shadow_bundle = shadow_memory.augment(bundle)
            step_fn = jax.jit(
                lambda b, obs, st: shadow_memory.step(b, obs, st, arm=model)
            )
            return shadow_bundle, step_fn, str(args.name)

        if args.register is None:
            raise ValueError(f"--register is required for --model {model}")
        gate = _load_gate(args.register / f"{args.name}.npz" if args.register.is_dir() else args.register)
        if gate.shape != (65,) or not np.isfinite(gate).all():
            raise ValueError("Invalid goal register gate")
        if model in ("dual", "cold"):
            from experiments import dual_memory

            dual_bundle = dual_memory.augment(bundle, gate)
            step_fn = jax.jit(
                lambda b, obs, st: dual_memory.step(b, obs, st, arm=model)
            )
            return dual_bundle, step_fn, str(args.name)

        if model in ROUTE_ARM_BY_MODEL:
            if args.router is None:
                raise ValueError(f"--router is required for --model {model}")
            router_path = (
                args.router / f"{args.name}.npz" if args.router.is_dir() else args.router
            )
            router = _load_router(router_path)
            if router.shape != (5,) or not np.isfinite(router).all():
                raise ValueError("Invalid router weights")
            from experiments import dual_memory, route_memory

            dual_bundle = dual_memory.augment(bundle, gate)
            routed_bundle = route_memory.augment(dual_bundle, router)
            arm = ROUTE_ARM_BY_MODEL[model]
            step_fn = jax.jit(
                lambda b, obs, st: route_memory.step(b, obs, st, arm=arm)
            )
            return routed_bundle, step_fn, str(args.name)

        from experiments import goal_register

        reg_bundle = goal_register.augment(bundle, gate)
        arm = "protected" if model == "protected" else "learned"
        step_fn = jax.jit(lambda b, obs, st: goal_register.step(b, obs, st, arm=arm))
        return reg_bundle, step_fn, str(args.name)

    raise ValueError(f"Unknown model {model!r}; expected one of {VALID_MODELS}")


def run_j691_panel(
    params: Mapping[str, Any],
    step_fn: Callable[..., Any],
    *,
    checkpoint_label: str,
    out_dir: Path | str,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    delays: Sequence[int] = goal_pulse.DELAYS,
    orders: Sequence[int] = goal_pulse.ORDERS,
    goals: Sequence[int] = goal_pulse.GOALS,
    mode: str = goal_pulse.MODE,
    base_encode: Optional[Callable[[np.ndarray, Optional[int], str], np.ndarray]] = None,
    change_tick: int = 2,
) -> Dict[str, Any]:
    """Run all six J691 goal-pulse conditions on the single frozen bundle."""
    if type(change_tick) is not int or change_tick not in (1, 2, 3):
        raise ValueError(
            f"Expected change_tick in (1, 2, 3), got {change_tick!r}"
        )
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    from experiments import feedback_batch, feedback_eval, memory_world

    encode_base = base_encode if base_encode is not None else feedback_batch.encode
    seed_list = [int(s) for s in seeds]
    paths = {key: out_path / fname for key, fname in goal_pulse.FILE_NAMES.items()}
    counts = {key: 0 for key in goal_pulse.FILE_NAMES}

    with jax.default_matmul_precision("highest"):
        handles = {key: paths[key].open("x", encoding="utf-8") for key in goal_pulse.FILE_NAMES}
        try:
            for seed in seed_list:
                for delay in delays:
                    delay_i = int(delay)
                    for order in orders:
                        order_i = int(order)
                        for goal in goals:
                            goal_i = int(goal)
                            init_vecs: Dict[str, np.ndarray] = {}
                            for rel in goal_pulse.RELATIONS:
                                init_g = goal_pulse.initial_goal_for(rel, goal_i)
                                twin = memory_world.make_world(
                                    seed=seed,
                                    delay=delay_i,
                                    order=order_i,
                                    goal=init_g,
                                    mode=mode,
                                )
                                init_vecs[rel] = np.array(
                                    twin.goal_vec, dtype=np.float32, copy=True
                                )
                            for key, sched, rel in goal_pulse.SCHEDULE:
                                enc_kwargs: Dict[str, Any] = {
                                    "base_encode": encode_base,
                                }
                                if change_tick != 2:
                                    enc_kwargs["change_tick"] = change_tick
                                encode_fn = goal_pulse.make_episode_encoder(
                                    sched,
                                    init_vecs[rel],
                                    **enc_kwargs,
                                )
                                row = feedback_eval.run_memory_episode(
                                    policy_name=str(checkpoint_label),
                                    arm=goal_pulse.MEMORY_VARIANT,
                                    seed=seed,
                                    delay=delay_i,
                                    order=order_i,
                                    goal=goal_i,
                                    mode=mode,
                                    params=params,
                                    step_fn=step_fn,
                                    encode_fn=encode_fn,
                                )
                                handles[key].write(json.dumps(row) + "\n")
                                counts[key] += 1
        finally:
            for fh in handles.values():
                fh.close()

    score_kwargs: Dict[str, Any] = {
        "seeds": tuple(seed_list),
        "expected_policies": (str(checkpoint_label),),
        "delays": tuple(int(d) for d in delays),
        "orders": tuple(int(o) for o in orders),
        "goals": tuple(int(g) for g in goals),
        "modes": (str(mode),),
    }
    if change_tick != 2:
        score_kwargs["change_tick"] = change_tick
    scores = pulse_score.score(out_path, **score_kwargs)
    scores_path = out_path / goal_pulse.SCORES_FILE
    scores_path.write_text(
        json.dumps(scores, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "counts": counts,
        "paths": {k: str(v) for k, v in paths.items()},
        "scores_path": str(scores_path),
        "scores": scores,
    }


def run_panel(
    params: Mapping[str, Any],
    step_fn: Callable[..., Any],
    *,
    model: str,
    checkpoint_label: str,
    out_dir: Path | str,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    base_encode: Optional[Callable[[np.ndarray, Optional[int], str], np.ndarray]] = None,
    render_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    delays_j695: Sequence[int] = flagship_replay.DELAYS,
    orders_j695: Sequence[int] = flagship_replay.ORDERS,
    goals_j695: Sequence[int] = flagship_replay.GOALS,
    variants_j695: Sequence[str] = flagship_replay.VARIANTS,
    modes_j695: Sequence[str] = flagship_replay.MODES,
    delays_j691: Sequence[int] = goal_pulse.DELAYS,
    orders_j691: Sequence[int] = goal_pulse.ORDERS,
    goals_j691: Sequence[int] = goal_pulse.GOALS,
) -> Dict[str, Any]:
    """Run J695 + J691 on one frozen checkpoint and write ``panel_summary.json``."""
    if model not in VALID_MODELS:
        raise ValueError(f"Unknown model {model!r}; expected one of {VALID_MODELS}")

    out_path = Path(out_dir)
    _refuse_overwrite(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    seed_list = [int(s) for s in seeds]
    if not seed_list or len(set(seed_list)) != len(seed_list):
        raise ValueError("seeds must be non-empty and unique")

    digest_before = numeric_tree_digest(params)
    stored_entries = count_stored_entries(params)
    state_width = int(np.asarray(params["h0"]).size)
    renderer = render_fn if render_fn is not None else _make_renderer(state_width)

    from experiments import feedback_batch

    encode_base = base_encode if base_encode is not None else feedback_batch.encode

    j695_dir = out_path / "j695_replay"
    j695_summary = flagship_replay.run_replay(
        params,
        checkpoint_label=str(checkpoint_label),
        active_params=EXPECTED_ACTIVE_PARAMS[model],
        checkpoint_sha256=digest_before,
        out_dir=j695_dir,
        step_fn=step_fn,
        seeds=seed_list,
        delays=delays_j695,
        orders=orders_j695,
        goals=goals_j695,
        variants=variants_j695,
        modes=modes_j695,
        base_encode=encode_base,
        render_fn=renderer,
    )

    j691_dir = out_path / "j691_pulse"
    j691_result = run_j691_panel(
        params,
        step_fn,
        checkpoint_label=str(checkpoint_label),
        out_dir=j691_dir,
        seeds=seed_list,
        delays=delays_j691,
        orders=orders_j691,
        goals=goals_j691,
        base_encode=encode_base,
    )

    digest_after = numeric_tree_digest(params)
    digest_stable = digest_before == digest_after
    if not digest_stable:
        raise RuntimeError(
            f"Frozen checkpoint digest changed during panel: {digest_before} != {digest_after}"
        )

    summary: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "model": str(model),
        "checkpoint_label": str(checkpoint_label),
        "digest_sha256": digest_before,
        "digest_stable": digest_stable,
        "stored_entries": stored_entries,
        "active_params_expected": EXPECTED_ACTIVE_PARAMS[model],
        "state_width": state_width,
        "state_width_expected": EXPECTED_STATE_WIDTH[model],
        "seeds": seed_list,
        "promotion": False,
        "j695": {
            "dir": str(j695_dir),
            "summary": j695_summary,
        },
        "j691": {
            "dir": str(j691_dir),
            "counts": j691_result["counts"],
            "scores_path": j691_result["scores_path"],
            "scores": j691_result["scores"],
        },
    }

    summary_path = out_path / "panel_summary.json"
    with summary_path.open("x", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)
        fh.write("\n")

    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.checkpoint_panel",
        description=f"{EXPERIMENT_ID} unified frozen-checkpoint panel (J695 + J691).",
    )
    parser.add_argument(
        "--model",
        choices=list(VALID_MODELS),
        required=True,
        help="Model type: flagship, compact, register, protected, shadow, reset, hold, dual, cold, routed, erased_route, or constant_route.",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Flagship .npz checkpoint.")
    parser.add_argument("--base", type=Path, default=None)
    parser.add_argument("--predictive", type=Path, default=None)
    parser.add_argument("--fit", type=Path, default=None)
    parser.add_argument("--compact", type=Path, default=None)
    parser.add_argument("--trained", type=Path, default=None)
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--register", type=Path, default=None, help="J697 trained gate directory/file.")
    parser.add_argument("--router", type=Path, default=None, help="Trained router weights NPZ (key: router).")
    parser.add_argument("--out", type=Path, required=True, help="New output directory.")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="Explicit integer seeds (default: 11).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)
    params, step_fn, label = _load_model(args)
    summary = run_panel(
        params,
        step_fn,
        model=str(args.model),
        checkpoint_label=label,
        out_dir=args.out,
        seeds=args.seeds,
    )
    print(
        f"wrote {EXPERIMENT_ID} ({summary['model']}:{summary['checkpoint_label']}) "
        f"to {args.out}; digest={summary['digest_sha256'][:12]} stable={summary['digest_stable']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
