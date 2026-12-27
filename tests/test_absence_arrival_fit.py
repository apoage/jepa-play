"""Unit tests for J666-absence-fit (experiments.absence_arrival_fit)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple

import numpy as np
import pytest

from experiments import absence_arrival_fit
from experiments import arrival_fit


def _make_mock_base_batch(
    *,
    n_seeds: int = 2,
    seq_len: int = 8,
    obs_dim: int = 70,
    delays: Tuple[int, ...] = (1, 2),
    n_orders: int = 1,
    n_goals: int = 1,
    n_modes: int = 1,
    goal_start: int = 32,
    goal_end: int = 64,
) -> Dict[str, np.ndarray]:
    """Build a valid synthetic paired early/late timing batch."""
    inner = n_orders * n_goals * n_modes
    block = len(delays) * inner
    n_early = n_seeds * block
    n_rows = 2 * n_early

    rng = np.random.default_rng(1234)
    obs = rng.normal(loc=1.0, scale=0.5, size=(n_rows, seq_len, obs_dim)).astype(
        np.float32
    )
    actions = rng.integers(0, 5, size=(n_rows, seq_len), dtype=np.int32)
    valid = np.ones((n_rows, seq_len), dtype=bool)

    idx = 0
    for _ in range(n_seeds):
        for delay in delays:
            for _ in range(inner):
                early_i = 2 * idx
                late_i = 2 * idx + 1
                # Make late row match early row, then mask goal before delay+3.
                obs[late_i] = obs[early_i]
                obs[late_i, : delay + 3, goal_start:goal_end] = 0.0
                actions[late_i] = actions[early_i]
                valid[late_i] = valid[early_i]
                idx += 1

    return {"obs": obs, "actions": actions, "valid": valid}


def test_transform_arrival_batch_masks_and_unchanged_rows() -> None:
    delays = (1, 2)
    base = _make_mock_base_batch(
        n_seeds=2, seq_len=8, obs_dim=70, delays=delays, n_orders=1, n_goals=1, n_modes=1
    )
    expanded = arrival_fit.build_arrival_batch(
        base, delays=delays, n_orders=1, n_goals=1, n_modes=1
    )
    snapshot_obs = expanded["obs"].copy()
    snapshot_act = expanded["actions"].copy()
    snapshot_val = expanded["valid"].copy()

    out = absence_arrival_fit.transform_arrival_batch(
        expanded, delays=delays, n_orders=1, n_goals=1, n_modes=1
    )

    # Original input batch must not be mutated.
    assert np.array_equal(expanded["obs"], snapshot_obs)
    assert np.array_equal(expanded["actions"], snapshot_act)
    assert np.array_equal(expanded["valid"], snapshot_val)

    n_early = len(base["obs"]) // 2
    assert len(out["obs"]) == len(expanded["obs"]) == 4 * n_early

    # Paired early/late rows must be completely unchanged.
    assert np.array_equal(out["obs"][: 2 * n_early], expanded["obs"][: 2 * n_early])
    assert np.array_equal(
        out["actions"][: 2 * n_early], expanded["actions"][: 2 * n_early]
    )
    assert np.array_equal(out["valid"][: 2 * n_early], expanded["valid"][: 2 * n_early])

    # n_orders=n_goals=n_modes=1, delays=(1,2) => block=2.
    # i=0 (seed 0, delay=1): replace v1 (row 8), keep v2 (row 12)
    # i=1 (seed 0, delay=2): replace v1 (row 9), keep v2 (row 13)
    # i=2 (seed 1, delay=1): keep v1 (row 10), replace v2 (row 14)
    # i=3 (seed 1, delay=2): keep v1 (row 11), replace v2 (row 15)
    replaced = {
        2 * n_early + 0: 1 + 3,
        2 * n_early + 1: 2 + 3,
        3 * n_early + 2: 1 + 3,
        3 * n_early + 3: 2 + 3,
    }
    unchanged_variants = {
        2 * n_early + 2,
        2 * n_early + 3,
        3 * n_early + 0,
        3 * n_early + 1,
    }

    for row_idx in unchanged_variants:
        assert np.array_equal(out["obs"][row_idx], expanded["obs"][row_idx])
        assert np.array_equal(out["actions"][row_idx], expanded["actions"][row_idx])
        assert np.array_equal(out["valid"][row_idx], expanded["valid"][row_idx])

    gs, ge = absence_arrival_fit.GOAL_START, absence_arrival_fit.GOAL_END
    for row_idx, fork_t in replaced.items():
        # Prefix through fork inclusive: valid preserved, non-goal preserved, goal zeroed.
        assert np.array_equal(
            out["valid"][row_idx, : fork_t + 1],
            expanded["valid"][row_idx, : fork_t + 1],
        )
        assert np.array_equal(
            out["obs"][row_idx, : fork_t + 1, :gs],
            expanded["obs"][row_idx, : fork_t + 1, :gs],
        )
        assert np.array_equal(
            out["obs"][row_idx, : fork_t + 1, ge:],
            expanded["obs"][row_idx, : fork_t + 1, ge:],
        )
        assert np.all(out["obs"][row_idx, : fork_t + 1, gs:ge] == 0.0)

        # Prefix actions before fork retained, fork action is ABSTAIN (5).
        assert np.array_equal(
            out["actions"][row_idx, :fork_t],
            expanded["actions"][row_idx, :fork_t],
        )
        assert int(out["actions"][row_idx, fork_t]) == 5

        # Subsequent steps zeroed and masked invalid.
        assert np.all(out["obs"][row_idx, fork_t + 1 :] == 0.0)
        assert np.all(out["actions"][row_idx, fork_t + 1 :] == 0)
        assert not np.any(out["valid"][row_idx, fork_t + 1 :])


def test_transform_arrival_batch_rejects_invalid_fork_and_shape() -> None:
    bad_batch = {
        "obs": np.zeros((6, 8, 70), dtype=np.float32),
        "actions": np.zeros((6, 8), dtype=np.int32),
        "valid": np.ones((6, 8), dtype=bool),
    }
    with pytest.raises(ValueError, match="divisible by 4"):
        absence_arrival_fit.transform_arrival_batch(
            bad_batch, delays=(1, 2), n_orders=1, n_goals=1, n_modes=1
        )

    base = _make_mock_base_batch(
        n_seeds=2, seq_len=5, obs_dim=70, delays=(1, 2), n_orders=1, n_goals=1, n_modes=1
    )
    expanded = arrival_fit.build_arrival_batch(
        base, delays=(1, 2), n_orders=1, n_goals=1, n_modes=1
    )
    with pytest.raises(ValueError, match="exceeds sequence length"):
        absence_arrival_fit.transform_arrival_batch(
            expanded, delays=(1, 2), n_orders=1, n_goals=1, n_modes=1
        )


def test_run_absence_arrival_fit_uses_trainer_injection_and_provenance(
    tmp_path: Path,
) -> None:
    delays = (1, 2)
    base = _make_mock_base_batch(
        n_seeds=2, seq_len=8, obs_dim=70, delays=delays, n_orders=1, n_goals=1, n_modes=1
    )
    seen_batches: list[Mapping[str, Any]] = []
    seen_kwargs: list[Dict[str, Any]] = []

    def fake_builder(*, seeds: Any) -> Dict[str, Any]:
        return base

    def fake_loader(
        base_dir: Any, pred_dir: Any, fit_dir: Any, family: str, name: str
    ) -> Mapping[str, Any]:
        return {"base": {"w": np.zeros((2,), dtype=np.float32)}, "read_map": np.zeros((2,), dtype=np.float32)}

    def fake_trainer(
        bundle: Mapping[str, Any],
        batch: Mapping[str, Any],
        *,
        fit_seed: int,
        epochs: int,
        batch_size: int,
        learning_rate: float,
    ) -> Tuple[Mapping[str, Any], Any, Dict[str, Any]]:
        seen_batches.append(batch)
        seen_kwargs.append(
            {
                "fit_seed": fit_seed,
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
            }
        )
        return dict(bundle["base"]), bundle["read_map"], {"mock_loss": 0.0}

    out_dir = tmp_path / "j666_out"
    summary = absence_arrival_fit.run_absence_arrival_fit(
        tmp_path / "base",
        tmp_path / "pred",
        tmp_path / "fit",
        out_dir=out_dir,
        expected_names=("rotated_2901",),
        seeds=(640000, 640001),
        epochs=4,
        batch_size=64,
        learning_rate=3e-4,
        delays=delays,
        n_orders=1,
        n_goals=1,
        n_modes=1,
        batch_builder=fake_builder,
        policy_loader=fake_loader,
        trainer=fake_trainer,
    )

    assert len(seen_batches) == 1
    assert seen_kwargs[0] == {
        "fit_seed": 2901,
        "epochs": 4,
        "batch_size": 64,
        "learning_rate": 3e-4,
    }
    assert len(seen_batches[0]["obs"]) == 16
    assert int(seen_batches[0]["actions"][8, 4]) == 5
    assert int(seen_batches[0]["actions"][9, 5]) == 5
    assert int(seen_batches[0]["actions"][14, 4]) == 5
    assert int(seen_batches[0]["actions"][15, 5]) == 5

    assert summary["experiment_id"] == "J666-absence-fit"
    assert summary["base_experiment_id"] == "J660-arrival-fit"
    assert summary["n_examples"] == 16
    assert summary["n_replaced_examples"] == 4
    assert summary["n_unchanged_examples"] == 12
    assert summary["abstain_action"] == 5
    assert (out_dir / "rotated_2901.npz").exists()

    written = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert written == summary


def test_cli_parser_matches_arrival_fit() -> None:
    parser = absence_arrival_fit._build_parser()
    args = parser.parse_args(
        ["--base", "b", "--predictive", "p", "--fit", "f", "--out", "o"]
    )
    assert args.base == Path("b")
    assert args.predictive == Path("p")
    assert args.fit == Path("f")
    assert args.out == Path("o")
