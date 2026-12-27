"""J613-live-eval: Closed-loop evaluation and scoring of live JEPA prediction policy.

Loads frozen base and predictive checkpoints via
``experiments.live_prediction_fit.load_sources(base, predictive, name)`` and
fitted ``read_map`` arrays from ``FIT/{normal,shuffled}/rotated_290{1,2,3}.npz``
(key ``read_map`` only, shape ``(7, 33)``, FP32, finite, ``allow_pickle=False``).

Evaluates all four arms (``normal``, ``reverse``, ``erased``, ``shuffled``)
using ``experiments.live_predictor.step`` via ``experiments.late_live.run_eval``
with a full 144-dim recurrent state carried in ``h0`` and no simulator metadata.
Scores with ``experiments.read_live.score_live`` using the exact J588 gate
(delays 1 and 3, both orders and goals, ``early``/``late``/``never``).

All sibling ``experiments.*`` imports are lazy for mock testing.

CLI:
    python -m experiments.live_prediction_eval --base DIR --predictive DIR --fit DIR --out NEW_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

EXPERIMENT_ID: str = "J613-live-eval"
EXPECTED_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)
PREDICTIVE_NAMES: Tuple[str, ...] = ("11", "12", "13")
TEST_SEEDS: Tuple[int, ...] = tuple(range(613000, 613032))
ARMS: Tuple[str, ...] = ("normal", "reverse", "erased", "shuffled")
DELAYS: Tuple[int, ...] = (1, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
VARIANTS: Tuple[str, ...] = ("early", "late", "never")
THRESHOLD_BY_DELAY: Dict[int, int] = {1: 29, 3: 26}
MIN_SHUFFLED_GAIN: int = 15
READ_MAP_KEY: str = "read_map"
READ_MAP_SHAPE: Tuple[int, int] = (7, 33)
FULL_STATE_SIZE: int = 144


def _get_live_prediction_fit() -> Any:
    from experiments import live_prediction_fit

    return live_prediction_fit


def _get_live_predictor() -> Any:
    from experiments import live_predictor

    return live_predictor


def _get_late_live() -> Any:
    from experiments import late_live

    return late_live


def _get_read_live() -> Any:
    from experiments import read_live

    return read_live


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"Output directory exists and is not empty: {out_dir}"
            )


def load_read_map(path: Path | str) -> jax.Array:
    """Safely load a fitted ``read_map`` NPZ (key ``read_map`` only, ``(7, 33)`` FP32, finite)."""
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
    """Build a policy bundle suitable for ``late_live.run_eval`` using ``load_sources``."""
    fit_mod = _get_live_prediction_fit()
    predictor = _get_live_predictor()

    base, params, target = fit_mod.load_sources(
        Path(base_dir), Path(predictive_dir), str(name)
    )
    h0 = jnp.asarray(predictor.initial_state(base, params), dtype=jnp.float32)
    if h0.shape != (full_state_size,):
        raise ValueError(
            f"Expected initial state shape ({full_state_size},) for {name!r}, got {h0.shape}"
        )
    if not bool(jnp.all(jnp.isfinite(h0))):
        raise ValueError(f"Non-finite initial state for policy {name!r}")

    return {
        "h0": h0,
        "base": base,
        "params": params,
        "target": target,
        "read_map": jnp.asarray(read_map, dtype=jnp.float32),
    }


def make_arm_step(
    arm: str,
) -> Callable[[Mapping[str, Any], jax.Array, jax.Array], Any]:
    """Build a ``jax.jit``-compiled step adapter for ``live_predictor.step`` with static ``arm``."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")
    predictor = _get_live_predictor()

    def _step(
        bundle: Mapping[str, Any],
        observation: jax.Array,
        state: jax.Array,
    ) -> Any:
        return predictor.step(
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
    seeds: Iterable[int] = TEST_SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    variants: Sequence[str] = VARIANTS,
    threshold_by_delay: Mapping[int, int] = THRESHOLD_BY_DELAY,
    min_shuffled_gain: int = MIN_SHUFFLED_GAIN,
    full_state_size: int = FULL_STATE_SIZE,
) -> Dict[str, Any]:
    """Run closed-loop J613 evaluation across all arms and write ``OUT/scores.json``."""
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

    late_live = _get_late_live()
    read_live = _get_read_live()
    seed_list = [int(s) for s in seeds]
    out_path.mkdir(parents=True, exist_ok=True)

    counts: Dict[str, int] = {}
    for arm in arms:
        arm_str = str(arm)
        step_fn = make_arm_step(arm_str)
        arm_policies = shuffled_policies if arm_str == "shuffled" else normal_policies
        arm_dir = out_path / arm_str
        counts[arm_str] = int(
            late_live.run_eval(
                arm_policies,
                out_dir=arm_dir,
                seeds=seed_list,
                delays=delays,
                orders=orders,
                goals=goals,
                variants=variants,
                step_fn=step_fn,
            )
        )

    scores = read_live.score_live(
        out_path,
        seeds=seed_list,
        policies=list(expected_names),
        threshold_by_delay=threshold_by_delay,
        min_shuffled_gain=min_shuffled_gain,
    )
    scores_path = out_path / "scores.json"
    scores_path.write_text(
        json.dumps(scores, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {"counts": counts, "scores": scores, "scores_path": str(scores_path)}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.live_prediction_eval",
        description=f"{EXPERIMENT_ID} closed-loop live JEPA prediction evaluation.",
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
        help="Fit directory containing normal/ and shuffled/ rotated_2901..2903.npz.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory for {arm}/episodes.jsonl and scores.json.",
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
    print(
        f"wrote live_prediction_eval episodes to {args.out}: {summary}; "
        f"passed={result['scores']['passed']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
