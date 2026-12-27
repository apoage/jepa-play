"""J660-arrival-fit: Joint supervised fine-tuning with intermediate reveal variants.

Builds on ``experiments.timing_fit`` (J641) without modifying historical modules:
  - Loads unmodified J621 visibility policy bundles for ``rotated_290{1,2,3}``.
  - Builds the original ``timing_batch`` (3,584 early/late rows for seeds 640000..31).
  - Verifies early/late observations, valid masks, and labels.
  - Appends two deterministically masked variants constructed from the early rows:
    reveal at ``t = 1`` and reveal at ``t = delay + 2`` (one step before late ``delay + 3``).
    Total: 7,168 rows.
  - Trains for 4 epochs at batch size 64 => 448 updates (equal to J641's 8 * 56 = 448).
  - Reuses ``timing_fit.train_policy`` directly with dependency injection for testing.

CLI (same as ``experiments.timing_fit``):
    python -m experiments.arrival_fit \\
        --base DIR --predictive DIR --fit DIR --out NEW_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from experiments import timing_fit

EXPERIMENT_ID: str = "J660-arrival-fit"
FAMILY: str = timing_fit.FAMILY
ARM: str = timing_fit.ARM
EXPECTED_POLICIES: Tuple[str, ...] = timing_fit.EXPECTED_POLICIES
TRAIN_SEEDS: Tuple[int, ...] = timing_fit.TRAIN_SEEDS
DELAYS: Tuple[int, ...] = (1, 2)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
N_MODES: int = 7
N_VARIANTS: int = 2
GOAL_START: int = 32
GOAL_END: int = 64
EPOCHS: int = 4
BATCH_SIZE: int = timing_fit.BATCH_SIZE
LEARNING_RATE: float = timing_fit.LEARNING_RATE


def _get_timing_batch() -> Any:
    from experiments import timing_batch

    return timing_batch


def _get_joint_goal_memory() -> Any:
    from experiments import joint_goal_memory

    return joint_goal_memory


def extra_reveal_steps(delay: int) -> Tuple[int, int]:
    """Return the two appended reveal steps for a given delay: ``(1, delay + 2)``."""
    return (1, int(delay) + 2)


def _row_delays(
    n_early: int,
    *,
    delays: Sequence[int] = DELAYS,
    n_orders: int = len(ORDERS),
    n_goals: int = len(GOALS),
    n_modes: int = N_MODES,
) -> np.ndarray:
    """Return the delay for each early row in ``timing_batch`` ordering.

    ``timing_batch`` iterates: seeds x delays x orders x goals x modes x (early, late).
    """
    inner = int(n_orders) * int(n_goals) * int(n_modes)
    block = len(delays) * inner
    if n_early <= 0 or n_early % block != 0:
        raise ValueError(
            f"Expected early row count divisible by {block} "
            f"(len(delays)={len(delays)} * inner={inner}), got {n_early}"
        )
    out = np.empty(n_early, dtype=np.int32)
    n_seeds = n_early // block
    idx = 0
    for _ in range(n_seeds):
        for delay in delays:
            out[idx : idx + inner] = int(delay)
            idx += inner
    return out


def verify_timing_batch_pairs(
    obs: np.ndarray,
    actions: np.ndarray,
    valid: np.ndarray,
    *,
    delays: Sequence[int] = DELAYS,
    n_orders: int = len(ORDERS),
    n_goals: int = len(GOALS),
    n_modes: int = N_MODES,
    goal_start: int = GOAL_START,
    goal_end: int = GOAL_END,
) -> np.ndarray:
    """Verify paired early/late rows in ``timing_batch`` and return per-pair delays."""
    n_rows, seq_len, obs_dim = obs.shape
    if n_rows % N_VARIANTS != 0:
        raise ValueError(f"Expected even number of paired rows, got {n_rows}")
    if obs_dim < goal_end:
        raise ValueError(f"Expected obs_dim >= {goal_end}, got {obs_dim}")

    n_early = n_rows // N_VARIANTS
    row_delays = _row_delays(
        n_early,
        delays=delays,
        n_orders=n_orders,
        n_goals=n_goals,
        n_modes=n_modes,
    )

    early_obs = obs[0::2]
    late_obs = obs[1::2]
    early_act = actions[0::2]
    late_act = actions[1::2]
    early_val = valid[0::2]
    late_val = valid[1::2]

    if not np.array_equal(early_val, late_val):
        raise ValueError("Paired early/late valid masks do not match")
    if not np.array_equal(early_act, late_act):
        raise ValueError("Paired early/late action labels do not match")

    # Non-goal channels must match exactly across all steps.
    non_goal_early = np.concatenate(
        [early_obs[..., :goal_start], early_obs[..., goal_end:]], axis=-1
    )
    non_goal_late = np.concatenate(
        [late_obs[..., :goal_start], late_obs[..., goal_end:]], axis=-1
    )
    if not np.array_equal(non_goal_early, non_goal_late):
        raise ValueError("Paired early/late non-goal observations do not match")

    # Check late goal masking before delay+3 and exact match from delay+3 onward.
    t_idx = np.arange(seq_len)[None, :]  # [1, T]
    reveal_late = (row_delays + 3)[:, None]  # [N_early, 1]
    masked_pos = (t_idx < reveal_late) & early_val
    revealed_pos = (t_idx >= reveal_late) & early_val

    if np.any(late_obs[..., goal_start:goal_end][masked_pos] != 0.0):
        raise ValueError("Late row has non-zero goal before delay+3")
    if not np.array_equal(
        early_obs[..., goal_start:goal_end][revealed_pos],
        late_obs[..., goal_start:goal_end][revealed_pos],
    ):
        raise ValueError("Paired early/late goal observations differ at/after delay+3")

    return row_delays


def build_arrival_batch(
    base_batch: Mapping[str, Any],
    *,
    delays: Sequence[int] = DELAYS,
    n_orders: int = len(ORDERS),
    n_goals: int = len(GOALS),
    n_modes: int = N_MODES,
    goal_start: int = GOAL_START,
    goal_end: int = GOAL_END,
) -> Dict[str, np.ndarray]:
    """Keep exact early/late rows and append ``t=1`` and ``t=delay+2`` masked variants."""
    obs, actions, valid = timing_fit._validate_batch(base_batch)
    row_delays = verify_timing_batch_pairs(
        obs,
        actions,
        valid,
        delays=delays,
        n_orders=n_orders,
        n_goals=n_goals,
        n_modes=n_modes,
        goal_start=goal_start,
        goal_end=goal_end,
    )

    early_obs = obs[0::2]
    early_act = actions[0::2]
    early_val = valid[0::2]
    seq_len = obs.shape[1]
    t_idx = np.arange(seq_len)[None, :]  # [1, T]

    obs_v1 = early_obs.copy()
    mask_v1 = t_idx < 1
    obs_v1[..., goal_start:goal_end] = np.where(
        mask_v1[..., None], 0.0, obs_v1[..., goal_start:goal_end]
    )

    obs_v2 = early_obs.copy()
    reveal_v2 = (row_delays + 2)[:, None]  # [N_early, 1]
    mask_v2 = t_idx < reveal_v2
    obs_v2[..., goal_start:goal_end] = np.where(
        mask_v2[..., None], 0.0, obs_v2[..., goal_start:goal_end]
    )

    return {
        "obs": np.concatenate([obs, obs_v1, obs_v2], axis=0),
        "actions": np.concatenate([actions, early_act, early_act], axis=0),
        "valid": np.concatenate([valid, early_val, early_val], axis=0),
    }


def run_arrival_fit(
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
    trainer: Optional[Callable[..., Tuple[Mapping[str, Any], Any, Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Run J660 arrival-interpolation supervised fine-tuning."""
    out_path = Path(out_dir)
    timing_fit._refuse_overwrite(out_path)

    build_fn = batch_builder if batch_builder is not None else _get_timing_batch().build
    load_fn = (
        policy_loader if policy_loader is not None else _get_joint_goal_memory().load_policy
    )
    train_fn = trainer if trainer is not None else timing_fit.train_policy

    base_batch = build_fn(seeds=seeds)
    batch = build_arrival_batch(
        base_batch,
        delays=delays,
        n_orders=n_orders,
        n_goals=n_goals,
        n_modes=n_modes,
    )
    out_path.mkdir(parents=True, exist_ok=True)

    policy_metrics: Dict[str, Any] = {}
    saved_paths: Dict[str, str] = {}

    for name in expected_names:
        name_str = str(name)
        fit_seed = timing_fit._fit_seed_from_name(name_str)
        bundle = load_fn(base_dir, predictive_dir, fit_dir, FAMILY, name_str)
        trained_base, trained_rm, metrics = train_fn(
            bundle,
            batch,
            fit_seed=fit_seed,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
        )
        npz_path = out_path / f"{name_str}.npz"
        timing_fit._save_policy_npz(npz_path, trained_base, trained_rm)
        policy_metrics[name_str] = metrics
        saved_paths[name_str] = str(npz_path)

    summary: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "family": FAMILY,
        "arm": ARM,
        "n_train_seeds": len(seeds),
        "n_base_examples": int(len(base_batch["obs"])),
        "n_examples": int(len(batch["obs"])),
        "extra_reveals": ["t=1", "t=delay+2"],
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
        prog="python -m experiments.arrival_fit",
        description=f"{EXPERIMENT_ID} joint supervised fine-tuning with intermediate reveals.",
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
    result = run_arrival_fit(
        args.base,
        args.predictive,
        args.fit,
        out_dir=args.out,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
