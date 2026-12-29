"""Unit tests for J735-mixed-signals (experiments/signal_batch.py)."""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import signal_batch as sb


def _make_synthetic_timing_batch(
    n_seeds: int = 12,
    n_delays: int = 2,
    n_orders: int = 2,
    n_goals: int = 2,
    n_modes: int = 2,
    seq_len: int = 6,
    obs_dim: int = 64,
    *,
    prefix_mismatch: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a small synthetic paired early/late timing batch fixture.

    Early rows (even indices) encode distinct goal vectors per (seed, delay,
    order, goal, mode) in ``obs[..., 32:64]`` and non-zero sentinel features in
    ``obs[..., :32]`` so edits to non-goal features are immediately caught.
    """
    n_early = n_seeds * n_delays * n_orders * n_goals * n_modes
    obs_early = np.zeros((n_early, seq_len, obs_dim), dtype=np.float32)
    act_early = np.zeros((n_early, seq_len), dtype=np.int32)
    val_early = np.ones((n_early, seq_len), dtype=bool)

    grid_obs = obs_early.reshape(n_seeds, n_delays, n_orders, n_goals, n_modes, seq_len, obs_dim)
    grid_act = act_early.reshape(n_seeds, n_delays, n_orders, n_goals, n_modes, seq_len)

    for s in range(n_seeds):
        for d in range(n_delays):
            for o in range(n_orders):
                for g in range(n_goals):
                    for m in range(n_modes):
                        for t in range(seq_len):
                            # Non-goal features: unique per row and tick.
                            grid_obs[s, d, o, g, m, t, : sb.GOAL_START] = (
                                100.0 + s * 10.0 + d + 0.1 * o + 0.01 * g + 0.001 * m + t
                            )
                            # Goal features: clearly distinguish goal 0 vs goal 1 and tick.
                            grid_obs[s, d, o, g, m, t, sb.GOAL_START : sb.GOAL_END] = (
                                (1.0 if g == 1 else -1.0) * (10.0 + s + d * 0.5 + t * 0.1)
                            )
                        # Actions: shared across goals for prefix t < 3, divergent after.
                        grid_act[s, d, o, g, m, :3] = (s + d + o) % 4
                        grid_act[s, d, o, g, m, 3:] = (g + 1) % 4

    if prefix_mismatch:
        grid_act[0, 0, 0, 1, 0, 0] = (grid_act[0, 0, 0, 0, 0, 0] + 1) % 4

    # Pair each early row (even) with a late row (odd).
    obs = np.empty((2 * n_early, seq_len, obs_dim), dtype=np.float32)
    act = np.empty((2 * n_early, seq_len), dtype=np.int32)
    val = np.empty((2 * n_early, seq_len), dtype=bool)
    obs[0::2] = obs_early
    obs[1::2] = obs_early + 500.0  # distinct late marker
    act[0::2] = act_early
    act[1::2] = (act_early + 2) % 4
    val[0::2] = val_early
    val[1::2] = val_early
    return obs, act, val


def test_sample_assignments_balance_and_determinism() -> None:
    a1 = sb.sample_assignments(128, n_delays=2, rng_seed=735)
    a2 = sb.sample_assignments(128, n_delays=2, rng_seed=735)
    assert a1 == a2
    assert len(a1) == 2
    for d in range(2):
        counts = Counter(a1[d])
        assert set(counts.keys()) == set(sb.COMBOS)
        assert max(counts.values()) - min(counts.values()) <= 1
        assert sum(counts.values()) == 128


def test_transform_mixed_timing_batch_symmetry_timing_and_masks() -> None:
    n_seeds, n_delays, n_orders, n_goals, n_modes = 12, 2, 2, 2, 2
    seq_len, obs_dim = 6, 64
    obs, act, val = _make_synthetic_timing_batch(
        n_seeds=n_seeds,
        n_delays=n_delays,
        n_orders=n_orders,
        n_goals=n_goals,
        n_modes=n_modes,
        seq_len=seq_len,
        obs_dim=obs_dim,
    )
    out_obs, out_act, out_val = sb.transform_mixed_timing_batch(
        obs, act, val, n_seeds=n_seeds, n_delays=n_delays, n_orders=n_orders, n_goals=n_goals
    )
    n_early = n_seeds * n_delays * n_orders * n_goals * n_modes
    assert out_obs.shape == (2 * n_early, seq_len, obs_dim)
    assert out_act.shape == (2 * n_early, seq_len)
    assert out_val.shape == (2 * n_early, seq_len)
    assert out_obs.dtype == np.float32
    assert out_act.dtype == np.int32
    assert out_val.dtype == bool

    obs_early = obs[0::2].reshape(n_seeds, n_delays, n_orders, n_goals, n_modes, seq_len, obs_dim)
    retain = out_obs[:n_early].reshape(n_seeds, n_delays, n_orders, n_goals, n_modes, seq_len, obs_dim)
    revise = out_obs[n_early:].reshape(n_seeds, n_delays, n_orders, n_goals, n_modes, seq_len, obs_dim)
    assignments = sb.sample_assignments(n_seeds, n_delays, rng_seed=sb.RNG_SEED)

    # Non-goal features must be strictly unchanged everywhere.
    np.testing.assert_array_equal(retain[..., : sb.GOAL_START], obs_early[..., : sb.GOAL_START])
    np.testing.assert_array_equal(revise[..., : sb.GOAL_START], obs_early[..., : sb.GOAL_START])

    for d in range(n_delays):
        for s in range(n_seeds):
            schedule, tick = assignments[d][s]
            # Revise first `tick` goal slots match paired opposite early goal row across all orders/goals/modes.
            np.testing.assert_array_equal(
                revise[s, d, :, :, :, :tick, sb.GOAL_START : sb.GOAL_END],
                obs_early[s, d, :, ::-1, :, :tick, sb.GOAL_START : sb.GOAL_END],
            )
            # Retain first `tick` goal slots match original early goal row.
            np.testing.assert_array_equal(
                retain[s, d, :, :, :, :tick, sb.GOAL_START : sb.GOAL_END],
                obs_early[s, d, :, :, :, :tick, sb.GOAL_START : sb.GOAL_END],
            )
            # Both versions must actually show the final goal on the change tick.
            for variant in (retain, revise):
                np.testing.assert_array_equal(
                    variant[s, d, ..., tick, sb.GOAL_START:sb.GOAL_END],
                    obs_early[s, d, ..., tick, sb.GOAL_START:sb.GOAL_END],
                )
            if schedule == "pulse":
                assert np.all(retain[s, d, :, :, :, tick + 1:, sb.GOAL_START : sb.GOAL_END] == 0.0)
                assert np.all(revise[s, d, :, :, :, tick + 1:, sb.GOAL_START : sb.GOAL_END] == 0.0)
            else:
                np.testing.assert_array_equal(
                    retain[s, d, :, :, :, tick:, sb.GOAL_START : sb.GOAL_END],
                    obs_early[s, d, :, :, :, tick:, sb.GOAL_START : sb.GOAL_END],
                )
                np.testing.assert_array_equal(
                    revise[s, d, :, :, :, tick:, sb.GOAL_START : sb.GOAL_END],
                    obs_early[s, d, :, :, :, tick:, sb.GOAL_START : sb.GOAL_END],
                )

    # Actions and valid masks are preserved from early rows for both halves.
    np.testing.assert_array_equal(out_act[:n_early], act[0::2])
    np.testing.assert_array_equal(out_act[n_early:], act[0::2])
    np.testing.assert_array_equal(out_val[:n_early], val[0::2])
    np.testing.assert_array_equal(out_val[n_early:], val[0::2])


def test_transform_rejects_prefix_action_mismatch() -> None:
    obs, act, val = _make_synthetic_timing_batch(n_seeds=6, prefix_mismatch=True)
    with pytest.raises(ValueError, match="Initial action mismatch"):
        sb.transform_mixed_timing_batch(obs, act, val, n_seeds=6)


def test_build_batch_concatenates_original_and_mixed(monkeypatch: pytest.MonkeyPatch) -> None:
    obs, act, val = _make_synthetic_timing_batch(n_seeds=6)
    fake_tb = SimpleNamespace(build=lambda seeds: {"obs": obs, "actions": act, "valid": val})
    fake_tf = SimpleNamespace(_validate_batch=lambda b: (b["obs"], b["actions"], b["valid"]))
    monkeypatch.setattr(sb, "_get_timing_batch", lambda: fake_tb)
    monkeypatch.setattr(sb, "_get_timing_fit", lambda: fake_tf)

    out_obs, out_act, out_val = sb.build_batch(seeds=tuple(range(640000, 640006)))
    n_orig = obs.shape[0]
    assert out_obs.shape == (2 * n_orig, obs.shape[1], obs.shape[2])
    assert out_act.shape == (2 * n_orig, act.shape[1])
    assert out_val.shape == (2 * n_orig, val.shape[1])
    assert out_obs.dtype == np.float32
    assert out_act.dtype == np.int32
    assert out_val.dtype == bool

    # First half is original early+late batch unchanged.
    np.testing.assert_array_equal(out_obs[:n_orig], obs)
    np.testing.assert_array_equal(out_act[:n_orig], act)
    np.testing.assert_array_equal(out_val[:n_orig], val)
