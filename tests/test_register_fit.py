"""CPU mock tests for experiments.register_fit (J698-register-fit)."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import register_fit


class _StepOut(NamedTuple):
    state: jax.Array
    logits: jax.Array


def _make_mock_goal_register() -> types.ModuleType:
    mod = types.ModuleType("experiments.goal_register")

    def augment(bundle: dict[str, Any], gate: jax.Array) -> dict[str, Any]:
        out = dict(bundle)
        out["h0"] = jnp.concatenate(
            [jnp.asarray(bundle["h0"], dtype=jnp.float32), jnp.zeros((32,), dtype=jnp.float32)]
        )
        out["gate"] = gate
        return out

    def step(
        bundle: dict[str, Any],
        observation: jax.Array,
        state: jax.Array,
        *,
        arm: str = "learned",
    ) -> _StepOut:
        assert arm == "learned"
        gate = bundle["gate"]
        obs_slice = observation[..., :32]
        state_slice = state[..., :32]
        ones = jnp.ones_like(obs_slice[..., :1])
        r = jax.nn.sigmoid(jnp.dot(jnp.concatenate([obs_slice, state_slice, ones], axis=-1), gate))
        # Simple differentiable logits using r.
        logits = jnp.stack([r, -r, jnp.zeros_like(r)], axis=-1)
        return _StepOut(state=state, logits=logits)

    mod.augment = augment
    mod.step = step
    return mod


def test_transform_timing_batch_retain_revise_and_zeroing() -> None:
    n_seeds, n_delays, n_orders, n_goals, n_modes = 2, 2, 2, 2, 7
    seq_len, obs_dim = 12, 78
    n_early = n_seeds * n_delays * n_orders * n_goals * n_modes
    n_total = n_early * 2

    obs = np.zeros((n_total, seq_len, obs_dim), dtype=np.float32)
    actions = np.zeros((n_total, seq_len), dtype=np.int32)
    valid = np.ones((n_total, seq_len), dtype=bool)

    # Fill early rows (even indices) with distinguishable goal vectors.
    early_obs = obs[::2].reshape(n_seeds, n_delays, n_orders, n_goals, n_modes, seq_len, obs_dim)
    for g in range(n_goals):
        early_obs[:, :, :, g, :, :, 32:64] = float(g + 1)
    # Put non-goal marker at 0:32 to verify it is untouched.
    early_obs[:, :, :, :, :, :, :32] = 9.0
    actions[::2] = 1
    actions[1::2] = 2  # late rows should be ignored

    out_obs, out_act, out_val = register_fit.transform_timing_batch(
        obs, actions, valid, n_seeds=n_seeds
    )

    assert out_obs.shape == (2 * n_early, seq_len, obs_dim)
    assert out_act.shape == (2 * n_early, seq_len)
    assert out_val.shape == (2 * n_early, seq_len)

    # Labels come from early rows only, duplicated unchanged.
    assert np.all(out_act == 1)
    assert np.all(out_val)

    retain = out_obs[:n_early].reshape(n_seeds, n_delays, n_orders, n_goals, n_modes, seq_len, obs_dim)
    revise = out_obs[n_early:].reshape(n_seeds, n_delays, n_orders, n_goals, n_modes, seq_len, obs_dim)

    # Non-goal obs unchanged.
    assert np.all(retain[..., :32] == 9.0)
    assert np.all(revise[..., :32] == 9.0)

    # Retain keeps original goal at t=0,1,2 and zeros t>=3.
    assert np.all(retain[:, :, :, 0, :, :3, 32:64] == 1.0)
    assert np.all(retain[:, :, :, 1, :, :3, 32:64] == 2.0)
    assert np.all(retain[:, :, :, :, :, 3:, 32:64] == 0.0)

    # Revise swaps t=0,1 from opposite goal, keeps t=2 original, zeros t>=3.
    assert np.all(revise[:, :, :, 0, :, :2, 32:64] == 2.0)
    assert np.all(revise[:, :, :, 1, :, :2, 32:64] == 1.0)
    assert np.all(revise[:, :, :, 0, :, 2, 32:64] == 1.0)
    assert np.all(revise[:, :, :, 1, :, 2, 32:64] == 2.0)
    assert np.all(revise[:, :, :, :, :, 3:, 32:64] == 0.0)


def test_fit_gate_updates_only_gate_and_decreases_loss() -> None:
    gr = _make_mock_goal_register()
    bundle = {"h0": jnp.zeros((71,), dtype=jnp.float32)}
    obs = np.ones((16, 4, 78), dtype=np.float32)
    act = np.zeros((16, 4), dtype=np.int32)
    val = np.ones((16, 4), dtype=bool)

    gate, metrics = register_fit.fit_gate(
        bundle,
        obs,
        act,
        val,
        fit_seed=2901,
        epochs=4,
        batch_size=8,
        learning_rate=0.01,
        goal_register=gr,
    )

    assert gate.shape == (65,)
    assert gate.dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(gate)))
    assert metrics["total_steps"] == 8
    assert len(metrics["epoch_losses"]) == 4
    assert metrics["epoch_losses"][-1] < metrics["epoch_losses"][0]


def test_run_register_fit_saves_npz_and_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_gr = _make_mock_goal_register()
    mock_vb = types.ModuleType("experiments.visible_bridge")
    mock_vb.load_bundle = lambda *args, **kwargs: {"h0": jnp.zeros((71,), dtype=jnp.float32)}

    mock_tb = types.ModuleType("experiments.timing_batch")

    def _build(seeds: tuple[int, ...]) -> dict[str, np.ndarray]:
        n = len(seeds) * 2 * 2 * 2 * 7 * 2
        return {
            "obs": np.zeros((n, 12, 78), dtype=np.float32),
            "actions": np.zeros((n, 12), dtype=np.int32),
            "valid": np.ones((n, 12), dtype=bool),
        }

    mock_tb.build = _build

    mock_tf = types.ModuleType("experiments.timing_fit")
    mock_tf._validate_batch = lambda b: (b["obs"], b["actions"], b["valid"])
    mock_tf._fit_seed_from_name = lambda name: int(name.split("_")[-1])

    monkeypatch.setattr(register_fit, "_get_goal_register", lambda: mock_gr)
    monkeypatch.setattr(register_fit, "_get_visible_bridge", lambda: mock_vb)
    monkeypatch.setattr(register_fit, "_get_timing_batch", lambda: mock_tb)
    monkeypatch.setattr(register_fit, "_get_timing_fit", lambda: mock_tf)

    out_dir = tmp_path / "out"
    result = register_fit.run_register_fit(
        tmp_path / "base",
        tmp_path / "pred",
        tmp_path / "fit",
        tmp_path / "compact",
        tmp_path / "trained",
        out_dir=out_dir,
        expected_names=("rotated_2901",),
        seeds=(640000,),
        epochs=2,
        batch_size=64,
    )

    assert result["experiment_id"] == "J698-register-fit"
    npz_path = out_dir / "rotated_2901.npz"
    assert npz_path.exists()
    with np.load(npz_path) as data:
        assert "gate" in data
        assert data["gate"].shape == (65,)
        assert data["gate"].dtype == np.float32

    metrics_path = out_dir / "metrics.json"
    assert metrics_path.exists()
    loaded = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert "rotated_2901" in loaded["policies"]
