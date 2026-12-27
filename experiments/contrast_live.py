"""J577-contrast-live: Closed-loop evaluation of fixed recurrent contrast cell.

Loads frozen J570 dense checkpoints (``rotated_2901..2903.npz``), validates
``read_action.validate_params`` and ``policy_step.validate_alignment``, extends
them via ``experiments.contrast_cell.init`` (67-dim ``h0``), and evaluates each
arm (``normal``, ``reverse``, ``erased``) with ``jax.jit`` and static ``arm``
using ``experiments.late_live.run_eval``.

Writes ``OUT/{arm}/episodes.jsonl`` and refuses to overwrite existing outputs.
All sibling ``experiments.*`` imports are lazy for mock testing.

CLI:
    python -m experiments.contrast_live --fit path/dense --out OUT
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from jepa_play import policy_step, read_action

EXPERIMENT_ID: str = "J577-contrast-live"
EXPECTED_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)
SEEDS: Tuple[int, ...] = tuple(range(576000, 576032))
ARMS: Tuple[str, ...] = ("normal", "reverse", "erased")
DELAYS: Tuple[int, ...] = (1, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
VARIANTS: Tuple[str, ...] = ("early", "late", "never")
STATE_DIM: int = 67


def _get_contrast_cell():
    from experiments import contrast_cell

    return contrast_cell


def _get_late_live():
    from experiments import late_live

    return late_live


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"Output directory exists and is not empty: {out_dir}"
            )


def load_dense_policy(path: Path) -> Dict[str, jax.Array]:
    """Safely load a dense NPZ checkpoint and validate schema and alignment."""
    npz_path = Path(path)
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing dense checkpoint: {npz_path}")

    with np.load(npz_path, allow_pickle=False) as data:
        keys = set(data.files)
        expected_keys = set(read_action.PARAM_SHAPES.keys())
        if keys != expected_keys:
            missing = sorted(expected_keys - keys)
            extra = sorted(keys - expected_keys)
            raise ValueError(
                f"Dense checkpoint {npz_path} key mismatch: "
                f"missing={missing}, extra={extra}"
            )
        params: Dict[str, jax.Array] = {
            key: jnp.asarray(np.asarray(data[key], dtype=np.float32), dtype=jnp.float32)
            for key in sorted(expected_keys)
        }

    read_action.validate_params(params)
    policy_step.validate_alignment(params)
    return params


def load_dense_policies(
    fit_dir: Path | str,
    *,
    expected_names: Sequence[str] = EXPECTED_POLICIES,
) -> Dict[str, Dict[str, jax.Array]]:
    """Load all expected dense NPZ checkpoints from ``fit_dir``."""
    base_dir = Path(fit_dir)
    if not base_dir.is_dir():
        raise FileNotFoundError(f"Dense fit directory not found: {base_dir}")

    policies: Dict[str, Dict[str, jax.Array]] = {}
    for name in expected_names:
        policies[str(name)] = load_dense_policy(base_dir / f"{name}.npz")
    return policies


def make_arm_step(
    arm: str,
) -> Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], object]:
    """Build a ``jax.jit``-compiled step function with static ``arm``."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")
    contrast_cell = _get_contrast_cell()

    def _step(
        params: Mapping[str, jax.Array],
        observation: jax.Array,
        state: jax.Array,
    ):
        return contrast_cell.step(params, observation, state, arm=arm)

    return jax.jit(_step)


def run_live(
    fit_dir: Path | str,
    *,
    out_dir: Path | str,
    expected_names: Sequence[str] = EXPECTED_POLICIES,
    arms: Sequence[str] = ARMS,
    seeds: Iterable[int] = SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    variants: Sequence[str] = VARIANTS,
) -> Dict[str, int]:
    """Run closed-loop J577 contrast evaluation across all arms."""
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)

    for arm in arms:
        if arm not in ARMS:
            raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")

    raw_policies = load_dense_policies(fit_dir, expected_names=expected_names)
    contrast_cell = _get_contrast_cell()
    late_live = _get_late_live()

    initialized: Dict[str, Mapping[str, jax.Array]] = {}
    for name, params in raw_policies.items():
        read_action.validate_params(params)
        policy_step.validate_alignment(params)
        init_params = contrast_cell.init(params)
        h0_shape = tuple(jnp.asarray(init_params["h0"]).shape)
        if h0_shape != (STATE_DIM,):
            raise ValueError(
                f"contrast_cell.init({name!r}) produced h0 shape {h0_shape}, "
                f"expected ({STATE_DIM},)"
            )
        initialized[name] = init_params

    seed_list = [int(s) for s in seeds]
    counts: Dict[str, int] = {}
    out_path.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        step_fn = make_arm_step(str(arm))
        arm_dir = out_path / str(arm)
        counts[str(arm)] = int(
            late_live.run_eval(
                initialized,
                out_dir=arm_dir,
                seeds=seed_list,
                delays=delays,
                orders=orders,
                goals=goals,
                variants=variants,
                step_fn=step_fn,
            )
        )
    return counts


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.contrast_live",
        description=f"{EXPERIMENT_ID} closed-loop recurrent contrast evaluation.",
    )
    parser.add_argument(
        "--fit",
        type=Path,
        required=True,
        help="Directory containing dense rotated_2901..2903.npz checkpoints.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory for {arm}/episodes.jsonl.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)
    counts = run_live(args.fit, out_dir=args.out)
    summary = ", ".join(f"{arm}={count}" for arm, count in counts.items())
    print(f"wrote contrast_live episodes to {args.out}: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
