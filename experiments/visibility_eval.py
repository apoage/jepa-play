"""J623-visibility-eval: Closed-loop delayed and memory evaluation for visibility cell.

Loads frozen base and predictive checkpoints via
``experiments.visibility_fit.load_sources(base, predictive, name)`` and fitted
``read_map`` arrays from ``FIT/{normal,shuffled}/rotated_290{1,2,3}.npz``
(key ``read_map`` only, shape ``(7, 66)``, FP32, finite, ``allow_pickle=False``).

Runs two evaluations into a new output directory (refusing overwrite):
1. Delayed evaluation (seeds ``623000..623031``):
   Evaluates all four arms (``normal``, ``reverse``, ``erased``, ``shuffled``)
   using ``experiments.visibility_cell.step`` via ``experiments.late_live.run_eval``
   with a full 145-dim recurrent state carried in ``h0``. Writes
   ``OUT/{normal,shuffled,reverse,erased}/episodes.jsonl`` and scores with
   ``experiments.read_live.score_live`` to ``OUT/scores.json``.
2. Memory evaluation (seeds ``624000..624015``):
   Evaluates the same frozen ``normal`` bundles and matching zero-``read_map``
   controls across the full J617 grid (delays 1..3, orders 0..1, goals 0..1,
   all ``memory_world.MODES``) via ``experiments.feedback_eval.run_memory_episode``
   with ``arm="feedback"``. Writes ``OUT/memory/{normal,zero}.jsonl``.
   Memory scoring is handled separately by the lead.

All sibling ``experiments.*`` imports are lazy for mock testing.

CLI:
    python -m experiments.visibility_eval --base DIR --predictive DIR --fit DIR --out NEW_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

EXPERIMENT_ID: str = "J623-visibility-eval"
EXPECTED_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)
PREDICTIVE_NAMES: Tuple[str, ...] = ("11", "12", "13")

# Delayed evaluation grid (J613 protocol, J623 seeds).
DELAYED_SEEDS: Tuple[int, ...] = tuple(range(623000, 623032))
ARMS: Tuple[str, ...] = ("normal", "reverse", "erased", "shuffled")
DELAYED_DELAYS: Tuple[int, ...] = (1, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
VARIANTS: Tuple[str, ...] = ("early", "late", "never")
THRESHOLD_BY_DELAY: Dict[int, int] = {1: 29, 3: 26}
MIN_SHUFFLED_GAIN: int = 15

# Memory evaluation grid (J617 protocol, J624 seeds).
MEMORY_SEEDS: Tuple[int, ...] = tuple(range(624000, 624016))
MEMORY_DELAYS: Tuple[int, ...] = (1, 2, 3)

READ_MAP_KEY: str = "read_map"
READ_MAP_SHAPE: Tuple[int, int] = (7, 66)
FULL_STATE_SIZE: int = 145


def _get_visibility_fit() -> Any:
    from experiments import visibility_fit

    return visibility_fit


def _get_visibility_cell() -> Any:
    from experiments import visibility_cell

    return visibility_cell


def _get_late_live() -> Any:
    from experiments import late_live

    return late_live


def _get_read_live() -> Any:
    from experiments import read_live

    return read_live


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


def load_read_map(path: Path | str) -> jax.Array:
    """Safely load a fitted ``read_map`` NPZ (key ``read_map`` only, ``(7, 66)`` FP32, finite)."""
    npz_path = Path(path)
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing fit checkpoint: {npz_path}")

    with np.load(npz_path, allow_pickle=False) as data:
        keys = sorted(data.files)
        if keys != [READ_MAP_KEY]:
            raise ValueError(
                f"Expected only key {READ_MAP_KEY!r} in {npz_path}, got {keys}"
            )
        arr = np.asarray(data[READ_MAP_KEY])

    if arr.dtype != np.float32:
        raise ValueError(
            f"Expected float32 for {READ_MAP_KEY!r} in {npz_path}, got {arr.dtype}"
        )
    if arr.shape != READ_MAP_SHAPE:
        raise ValueError(
            f"Expected shape {READ_MAP_SHAPE} for {READ_MAP_KEY!r} in {npz_path}, got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values in {READ_MAP_KEY!r} from {npz_path}")

    return jnp.asarray(arr, dtype=jnp.float32)


def load_fit_read_maps(
    fit_dir: Path | str,
    *,
    kind: str,
    expected_names: Sequence[str] = EXPECTED_POLICIES,
) -> Dict[str, jax.Array]:
    """Load all fitted ``read_map`` arrays from ``fit_dir / kind``."""
    kind_dir = Path(fit_dir) / kind
    if not kind_dir.is_dir():
        raise FileNotFoundError(f"Fit directory not found: {kind_dir}")

    return {
        str(name): load_read_map(kind_dir / f"{name}.npz")
        for name in expected_names
    }


def load_policy_bundle(
    base_dir: Path | str,
    predictive_dir: Path | str,
    name: str,
    read_map: jax.Array,
    *,
    full_state_size: int = FULL_STATE_SIZE,
) -> Dict[str, Any]:
    """Build a policy bundle using ``visibility_fit.load_sources`` and ``visibility_cell.initial_state``."""
    fit_mod = _get_visibility_fit()
    cell_mod = _get_visibility_cell()

    base, params, target = fit_mod.load_sources(
        Path(base_dir), Path(predictive_dir), str(name)
    )
    h0 = jnp.asarray(cell_mod.initial_state(base, params), dtype=jnp.float32)
    if h0.shape != (full_state_size,):
        raise ValueError(
            f"Expected initial state shape ({full_state_size},) for {name!r}, got {h0.shape}"
        )
    if not bool(jnp.all(jnp.isfinite(h0))):
        raise ValueError(f"Non-finite initial state for policy {name!r}")

    rm = jnp.asarray(read_map, dtype=jnp.float32)
    if rm.shape != READ_MAP_SHAPE:
        raise ValueError(
            f"Expected read_map shape {READ_MAP_SHAPE} for {name!r}, got {rm.shape}"
        )
    if not bool(jnp.all(jnp.isfinite(rm))):
        raise ValueError(f"Non-finite read_map for policy {name!r}")

    return {
        "h0": h0,
        "base": base,
        "params": params,
        "target": target,
        "read_map": rm,
    }


def make_zero_control(bundle: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a shallow copy of ``bundle`` with only ``read_map`` set to zeros."""
    zero_bundle = dict(bundle)
    zero_bundle["read_map"] = jnp.zeros_like(
        jnp.asarray(bundle["read_map"], dtype=jnp.float32)
    )
    return zero_bundle


def make_arm_step(
    arm: str,
) -> Callable[[Mapping[str, Any], jax.Array, jax.Array], Any]:
    """Build a ``jax.jit``-compiled step adapter for ``visibility_cell.step`` with static ``arm``."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")
    cell_mod = _get_visibility_cell()

    def _step(
        bundle: Mapping[str, Any],
        observation: jax.Array,
        state: jax.Array,
    ) -> Any:
        return cell_mod.step(
            bundle["base"],
            bundle["params"],
            bundle["target"],
            bundle["read_map"],
            observation,
            state,
            arm=arm,
        )

    return jax.jit(_step)


def run_eval(
    base_dir: Path | str,
    predictive_dir: Path | str,
    fit_dir: Path | str,
    *,
    out_dir: Path | str,
    expected_names: Sequence[str] = EXPECTED_POLICIES,
    arms: Sequence[str] = ARMS,
    delayed_seeds: Iterable[int] = DELAYED_SEEDS,
    delayed_delays: Sequence[int] = DELAYED_DELAYS,
    memory_seeds: Iterable[int] = MEMORY_SEEDS,
    memory_delays: Sequence[int] = MEMORY_DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    variants: Sequence[str] = VARIANTS,
    modes: Optional[Sequence[str]] = None,
    threshold_by_delay: Mapping[int, int] = THRESHOLD_BY_DELAY,
    min_shuffled_gain: int = MIN_SHUFFLED_GAIN,
    full_state_size: int = FULL_STATE_SIZE,
    encode_fn: Optional[Callable[[np.ndarray, Optional[int], str], np.ndarray]] = None,
) -> Dict[str, Any]:
    """Run delayed (J613) and memory (J617) closed-loop evaluations."""
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)

    for arm in arms:
        if arm not in ARMS:
            raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")

    normal_maps = load_fit_read_maps(
        fit_dir, kind="normal", expected_names=expected_names
    )
    shuffled_maps = load_fit_read_maps(
        fit_dir, kind="shuffled", expected_names=expected_names
    )

    normal_policies: Dict[str, Dict[str, Any]] = {}
    shuffled_policies: Dict[str, Dict[str, Any]] = {}
    zero_policies: Dict[str, Dict[str, Any]] = {}
    for name in expected_names:
        name_str = str(name)
        bundle = load_policy_bundle(
            base_dir,
            predictive_dir,
            name_str,
            normal_maps[name_str],
            full_state_size=full_state_size,
        )
        normal_policies[name_str] = bundle
        shuf_bundle = dict(bundle)
        shuf_bundle["read_map"] = shuffled_maps[name_str]
        shuffled_policies[name_str] = shuf_bundle
        zero_policies[name_str] = make_zero_control(bundle)

    late_live = _get_late_live()
    read_live = _get_read_live()
    fb = _get_feedback_batch()
    fe = _get_feedback_eval()
    if modes is None:
        modes = _get_memory_world().MODES
    if encode_fn is None:
        encode_fn = fb.encode

    delayed_seed_list = [int(s) for s in delayed_seeds]
    memory_seed_list = [int(s) for s in memory_seeds]
    mode_list = [str(m) for m in modes]

    out_path.mkdir(parents=True, exist_ok=True)
    memory_dir = out_path / "memory"
    memory_dir.mkdir(parents=True, exist_ok=True)
    normal_mem_path = memory_dir / "normal.jsonl"
    zero_mem_path = memory_dir / "zero.jsonl"

    counts: Dict[str, int] = {}
    memory_normal_rows = 0
    memory_zero_rows = 0

    with jax.default_matmul_precision("highest"):
        for arm in arms:
            arm_str = str(arm)
            step_fn = make_arm_step(arm_str)
            arm_policies = (
                shuffled_policies if arm_str == "shuffled" else normal_policies
            )
            arm_dir = out_path / arm_str
            counts[arm_str] = int(
                late_live.run_eval(
                    arm_policies,
                    out_dir=arm_dir,
                    seeds=delayed_seed_list,
                    delays=delayed_delays,
                    orders=orders,
                    goals=goals,
                    variants=variants,
                    step_fn=step_fn,
                )
            )

        scores = read_live.score_live(
            out_path,
            seeds=delayed_seed_list,
            policies=list(expected_names),
            threshold_by_delay=threshold_by_delay,
            min_shuffled_gain=min_shuffled_gain,
        )
        scores_path = out_path / "scores.json"
        scores_path.write_text(
            json.dumps(scores, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        mem_step_fn = make_arm_step("normal")
        with (
            normal_mem_path.open("x", encoding="utf-8") as f_normal,
            zero_mem_path.open("x", encoding="utf-8") as f_zero,
        ):
            for name in expected_names:
                name_str = str(name)
                n_bundle = normal_policies[name_str]
                z_bundle = zero_policies[name_str]
                for seed in memory_seed_list:
                    for delay in memory_delays:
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
                                        step_fn=mem_step_fn,
                                        encode_fn=encode_fn,
                                    )
                                    f_normal.write(json.dumps(n_row) + "\n")
                                    memory_normal_rows += 1

                                    z_row = fe.run_memory_episode(
                                        policy_name=name_str,
                                        arm="feedback",
                                        seed=int(seed),
                                        delay=int(delay),
                                        order=int(order),
                                        goal=int(goal),
                                        mode=mode,
                                        params=z_bundle,
                                        step_fn=mem_step_fn,
                                        encode_fn=encode_fn,
                                    )
                                    f_zero.write(json.dumps(z_row) + "\n")
                                    memory_zero_rows += 1

    return {
        "counts": counts,
        "scores": scores,
        "scores_path": str(scores_path),
        "memory": {
            "normal_rows": memory_normal_rows,
            "zero_rows": memory_zero_rows,
            "normal_path": str(normal_mem_path),
            "zero_path": str(zero_mem_path),
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.visibility_eval",
        description=f"{EXPERIMENT_ID} closed-loop delayed and memory evaluation.",
    )
    parser.add_argument(
        "--base",
        type=Path,
        required=True,
        help="Directory containing combination_mixed_s2901..2903.npz.",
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
        help="Fit directory containing normal/ and shuffled/ rotated_2901..2903.npz.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory for {arm}/episodes.jsonl, scores.json, and memory/{normal,zero}.jsonl.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)
    result = run_eval(
        args.base,
        args.predictive,
        args.fit,
        out_dir=args.out,
    )
    counts = result["counts"]
    summary = ", ".join(f"{arm}={count}" for arm, count in counts.items())
    mem = result["memory"]
    print(
        f"wrote visibility_eval outputs to {args.out}: {summary}; "
        f"memory normal={mem['normal_rows']}, zero={mem['zero_rows']}; "
        f"passed={result['scores']['passed']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
