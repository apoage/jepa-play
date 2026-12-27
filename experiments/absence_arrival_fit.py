"""J666-absence-fit: Arrival-interpolation fine-tuning with explicit never-goal rows.

Reuses ``experiments.arrival_fit.run_arrival_fit`` via trainer injection so the
base ``timing_batch`` loading, pair verification, expansion, policy loading,
saving, and training loop remain identical to J660:
  - Builds the expanded J660 batch (7,168 rows for seeds 640000..31).
  - For each early row's seed offset:
      * even offset: replaces the ``t=1`` variant row with a never-goal trajectory.
      * odd offset: replaces the ``t=delay+2`` variant row with a never-goal trajectory.
  - Each never-goal trajectory keeps the valid prefix through ``t=delay+3``
    inclusive with goal channels zeroed, retains prefix actions before the fork,
    sets the fork action to ``ABSTAIN`` (5), and zeros observations, actions,
    and valid masks for ``t > delay+3``.
  - All other rows (original early/late pairs and the unreplaced variant) are
    unchanged.
  - Delegates training to ``timing_fit.train_policy`` with the same 4 epochs,
    batch size 64, 448 updates, and shuffle seeding.

CLI (same as ``experiments.arrival_fit``):
    python -m experiments.absence_arrival_fit \\
        --base DIR --predictive DIR --fit DIR --out NEW_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from experiments import arrival_fit
from experiments import timing_fit

EXPERIMENT_ID: str = "J666-absence-fit"
BASE_EXPERIMENT_ID: str = arrival_fit.EXPERIMENT_ID
FAMILY: str = arrival_fit.FAMILY
ARM: str = arrival_fit.ARM
EXPECTED_POLICIES: Tuple[str, ...] = arrival_fit.EXPECTED_POLICIES
TRAIN_SEEDS: Tuple[int, ...] = arrival_fit.TRAIN_SEEDS
DELAYS: Tuple[int, ...] = arrival_fit.DELAYS
ORDERS: Tuple[int, ...] = arrival_fit.ORDERS
GOALS: Tuple[int, ...] = arrival_fit.GOALS
N_MODES: int = arrival_fit.N_MODES
GOAL_START: int = arrival_fit.GOAL_START
GOAL_END: int = arrival_fit.GOAL_END
EPOCHS: int = arrival_fit.EPOCHS
BATCH_SIZE: int = arrival_fit.BATCH_SIZE
LEARNING_RATE: float = arrival_fit.LEARNING_RATE
ABSTAIN_ACTION: int = 5
FORK_OFFSET: int = 3
REPLACEMENT_RULE: str = "even_seed_offset->t=1, odd_seed_offset->t=delay+2"


def transform_arrival_batch(
    batch: Mapping[str, Any],
    *,
    delays: Sequence[int] = DELAYS,
    n_orders: int = len(ORDERS),
    n_goals: int = len(GOALS),
    n_modes: int = N_MODES,
    goal_start: int = GOAL_START,
    goal_end: int = GOAL_END,
    abstain_action: int = ABSTAIN_ACTION,
) -> Dict[str, np.ndarray]:
    """Replace half of the appended arrival variants with never-goal trajectories.

    Input ``batch`` must have ``4 * n_early`` rows in ``arrival_fit.build_arrival_batch``
    layout: ``[early/late pairs (2*n_early), t=1 variants (n_early), t=delay+2 variants (n_early)]``.
    Returns a new dict of copied numpy arrays without mutating ``batch``.
    """
    obs_in, actions_in, valid_in = timing_fit._validate_batch(batch)
    n_total, seq_len, obs_dim = obs_in.shape
    if n_total <= 0 or n_total % 4 != 0:
        raise ValueError(
            f"Expected expanded arrival batch row count divisible by 4, got {n_total}"
        )
    if obs_dim < goal_end:
        raise ValueError(f"Expected obs_dim >= {goal_end}, got {obs_dim}")

    n_early = n_total // 4
    inner = int(n_orders) * int(n_goals) * int(n_modes)
    block = len(delays) * inner
    if n_early <= 0 or n_early % block != 0:
        raise ValueError(
            f"Expected early row count divisible by {block} "
            f"(len(delays)={len(delays)} * inner={inner}), got {n_early}"
        )

    row_delays = arrival_fit._row_delays(
        n_early,
        delays=delays,
        n_orders=n_orders,
        n_goals=n_goals,
        n_modes=n_modes,
    )

    obs = obs_in.copy()
    actions = actions_in.copy()
    valid = valid_in.copy()

    v1_start = 2 * n_early
    v2_start = 3 * n_early

    for i in range(n_early):
        seed_offset = i // block
        target_idx = v1_start + i if (seed_offset % 2 == 0) else v2_start + i
        fork_t = int(row_delays[i]) + FORK_OFFSET
        if fork_t >= seq_len:
            raise ValueError(
                f"Fork step {fork_t} exceeds sequence length {seq_len} at early row {i}"
            )
        if not bool(valid[target_idx, fork_t]):
            raise ValueError(
                f"Fork step {fork_t} is invalid for target row {target_idx} (early row {i})"
            )

        # Keep valid prefix through fork inclusive, zero goal channels.
        obs[target_idx, : fork_t + 1, goal_start:goal_end] = 0.0
        # Retain prefix actions before fork, set fork action to ABSTAIN.
        actions[target_idx, fork_t] = int(abstain_action)
        # Zero subsequent observations, actions, and valid mask.
        if fork_t + 1 < seq_len:
            obs[target_idx, fork_t + 1 :, :] = 0.0
            actions[target_idx, fork_t + 1 :] = 0
            valid[target_idx, fork_t + 1 :] = False

    return {
        "obs": obs,
        "actions": actions,
        "valid": valid,
    }


def run_absence_arrival_fit(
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
    goal_start: int = GOAL_START,
    goal_end: int = GOAL_END,
    abstain_action: int = ABSTAIN_ACTION,
    batch_builder: Optional[Callable[..., Dict[str, Any]]] = None,
    policy_loader: Optional[Callable[..., Mapping[str, Any]]] = None,
    trainer: Optional[Callable[..., Tuple[Mapping[str, Any], Any, Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Run J666 absence-arrival fine-tuning by injecting a batch transform into J660."""
    delegate_trainer = trainer if trainer is not None else timing_fit.train_policy

    def _transform_and_train(
        bundle: Mapping[str, Any],
        batch: Mapping[str, Any],
        *,
        fit_seed: int,
        epochs: int,
        batch_size: int,
        learning_rate: float,
    ) -> Tuple[Mapping[str, Any], Any, Dict[str, Any]]:
        transformed = transform_arrival_batch(
            batch,
            delays=delays,
            n_orders=n_orders,
            n_goals=n_goals,
            n_modes=n_modes,
            goal_start=goal_start,
            goal_end=goal_end,
            abstain_action=abstain_action,
        )
        return delegate_trainer(
            bundle,
            transformed,
            fit_seed=fit_seed,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
        )

    summary = dict(
        arrival_fit.run_arrival_fit(
            base_dir,
            predictive_dir,
            fit_dir,
            out_dir=out_dir,
            expected_names=expected_names,
            seeds=seeds,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            delays=delays,
            n_orders=n_orders,
            n_goals=n_goals,
            n_modes=n_modes,
            batch_builder=batch_builder,
            policy_loader=policy_loader,
            trainer=_transform_and_train,
        )
    )

    n_early = int(summary["n_examples"]) // 4
    summary.update(
        {
            "experiment_id": EXPERIMENT_ID,
            "base_experiment_id": BASE_EXPERIMENT_ID,
            "abstain_action": int(abstain_action),
            "fork_step": "t=delay+3",
            "replacement_rule": REPLACEMENT_RULE,
            "n_replaced_examples": n_early,
            "n_unchanged_examples": int(summary["n_examples"]) - n_early,
        }
    )
    metrics_path = Path(out_dir) / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.absence_arrival_fit",
        description=(
            f"{EXPERIMENT_ID} arrival-interpolation fine-tuning with "
            "explicit never-goal trajectories."
        ),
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
    result = run_absence_arrival_fit(
        args.base,
        args.predictive,
        args.fit,
        out_dir=args.out,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
