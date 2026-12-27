"""CPU DEV mock tests for J564-held-fork (seeds 11..13 only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pytest

from experiments import held_fork, reveal_batch
from jepa_play import policy_step, read_action

MOCK_SEEDS = (11, 12, 13)


def _make_mock_policy(seed: int) -> Dict[str, np.ndarray]:
    """Create a valid aligned FP32 policy checkpoint matching PARAM_SHAPES."""
    rng = np.random.default_rng(seed)
    params: Dict[str, np.ndarray] = {}
    for key, shape in read_action.PARAM_SHAPES.items():
        if key == "h0":
            arr = np.zeros(shape, dtype=np.float32)
        else:
            arr = rng.normal(loc=0.0, scale=0.05, size=shape).astype(np.float32)
        params[key] = arr
    # Enforce canonical J273 alignment required by policy_step.validate_alignment.
    canon_w1, canon_b1 = policy_step._canonical_alignment_rows()
    params["w1"][: policy_step.ALIGNED_ROWS, :] = canon_w1
    params["b1"][: policy_step.ALIGNED_ROWS] = canon_b1
    return {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}


def _write_mock_fit_dir(fit_dir: Path) -> None:
    for arm_idx, arm in enumerate(held_fork.ARMS):
        arm_dir = fit_dir / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        for p_idx, name in enumerate(held_fork.POLICIES):
            params = _make_mock_policy(seed=100 * arm_idx + p_idx + 1)
            np.savez(arm_dir / f"{name}.npz", **params)


def test_build_variant_slices_matches_reveal_batch_ordering() -> None:
    batch = reveal_batch.build(MOCK_SEEDS)
    slices = held_fork.build_variant_slices(MOCK_SEEDS)

    expected_n = len(MOCK_SEEDS) * len(held_fork.ORDERS) * len(held_fork.GOALS)
    for variant in held_fork.VARIANTS:
        s = slices[variant]
        assert s["obs_prefix"].shape == (expected_n, held_fork.PREFIX_LEN, 78)
        assert s["obs_prefix"].dtype == np.float32
        assert s["target"].shape == (expected_n,)
        assert s["target"].dtype == np.int32
        assert s["seeds"].tolist() == [
            seed
            for seed in MOCK_SEEDS
            for _ in held_fork.ORDERS
            for _ in held_fork.GOALS
        ]

    # Verify exact equality against reveal_batch for first few indices
    # reveal_batch order: seed, order, goal, variant in ("early", "late", "never")
    assert np.array_equal(slices["early"]["obs_prefix"][0], batch["obs"][0, :5, :])
    assert np.array_equal(slices["late"]["obs_prefix"][0], batch["obs"][1, :5, :])
    assert slices["early"]["target"][0] == batch["actions"][0, 4]
    assert slices["late"]["target"][0] == batch["actions"][1, 4]


def test_build_late_control_identical_prefixes() -> None:
    slices = held_fork.build_variant_slices(MOCK_SEEDS)
    ctrl = held_fork.build_late_control(slices["late"])

    obs = ctrl["obs_prefix"]
    seeds = ctrl["seeds"]
    orders = ctrl["orders"]
    goals = ctrl["goals"]

    pairs = {}
    for i in range(obs.shape[0]):
        pairs.setdefault((int(seeds[i]), int(orders[i])), {})[int(goals[i])] = obs[i]

    assert len(pairs) == len(MOCK_SEEDS) * len(held_fork.ORDERS)
    for goal_map in pairs.values():
        assert np.array_equal(goal_map[0], goal_map[1])


def test_eval_prefix_logits_rejects_post_fork_inputs() -> None:
    params = _make_mock_policy(seed=7)
    bad_obs = np.zeros((2, 6, 78), dtype=np.float32)
    with pytest.raises(ValueError, match="no post-fork inputs"):
        held_fork.eval_prefix_logits(params, bad_obs)


def test_run_held_fork_end_to_end_mock(tmp_path: Path) -> None:
    fit_dir = tmp_path / "fit"
    out_dir = tmp_path / "out"
    _write_mock_fit_dir(fit_dir)

    payload = held_fork.run_held_fork(
        fit_dir,
        out_dir,
        train_seeds=MOCK_SEEDS,
        test_seeds=MOCK_SEEDS,
    )
    assert payload["experiment"] == held_fork.EXPERIMENT_ID
    assert payload["controls_valid"] is True
    assert payload["prefix_len"] == 5

    metrics_path = out_dir / "metrics.json"
    assert metrics_path.is_file()
    loaded = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert loaded["controls_valid"] is True

    expected_n = len(MOCK_SEEDS) * len(held_fork.ORDERS) * len(held_fork.GOALS)
    for arm in held_fork.ARMS:
        for fit_name in held_fork.POLICIES:
            for split_name in ("train", "test"):
                res = loaded["results"][arm][fit_name][split_name]
                for variant in ("early", "late", "late_control"):
                    npz_path = (
                        out_dir / arm / fit_name / split_name / f"{variant}_t4_logits.npz"
                    )
                    assert npz_path.is_file()
                    with np.load(npz_path, allow_pickle=False) as data:
                        logits = data["logits"]
                        assert logits.shape == (expected_n, 7)
                        assert logits.dtype == np.float32
                        assert bool(np.all(np.isfinite(logits)))
                ctrl_res = res["late_control"]
                assert ctrl_res["identical_goal_logits"] is True
                assert ctrl_res["n_pairs_both_correct"] == 0

    with pytest.raises(FileExistsError):
        held_fork.run_held_fork(
            fit_dir,
            out_dir,
            train_seeds=MOCK_SEEDS,
            test_seeds=MOCK_SEEDS,
        )
