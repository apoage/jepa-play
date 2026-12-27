"""Tests for J635-resume-fit (alignment, numerical solve, shuffle, and CLI I/O)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import state_recovery_fit


class _MockVisibilityCell:
    """Minimal mock of visibility_cell matching the step/initial_state contract."""

    STATE_DIM = 40  # 32 base + 7 predictive + 1 visible

    @staticmethod
    def initial_state(_base, _params):
        s = jnp.zeros((_MockVisibilityCell.STATE_DIM,), dtype=jnp.float32)
        return s.at[-1].set(1.0)

    @staticmethod
    def step(_base, _params, _target, _read_map, obs, state, *, arm="normal"):
        del arm
        raw_goal = obs[:, 32:64]
        visible = (jnp.sum(raw_goal**2, axis=-1, keepdims=True) > 0).astype(jnp.float32)
        # Base state accumulates visible signal + obs[:32] so early/late differ.
        next_base = state[:, :32] * 0.5 + obs[:, :32] * 0.25 + visible * 2.0
        next_pred = state[:, 32:39] + 0.1
        next_state = jnp.concatenate([next_base, next_pred, visible], axis=-1)
        # Deterministic predicted action derived from obs[:, 0] + visible.
        action = (jnp.floor(jnp.abs(obs[:, 0]) * 10.0).astype(jnp.int32) + visible[:, 0].astype(jnp.int32)) % 7
        logits = jax.nn.one_hot(action, 7, dtype=jnp.float32)
        margin = jnp.ones((obs.shape[0],), dtype=jnp.float32)
        return SimpleNamespace(
            state=next_state,
            logits=logits,
            action=action,
            margin=margin,
            segment_latent=jax.lax.stop_gradient(next_state),
        )


def _make_triplet_batch(n_triplets: int = 4, t_max: int = 6):
    rng = np.random.default_rng(635)
    obs = np.zeros((3 * n_triplets, t_max, 78), dtype=np.float32)
    actions = np.zeros((3 * n_triplets, t_max), dtype=np.int32)
    valid = np.ones((3 * n_triplets, t_max), dtype=bool)

    for i in range(n_triplets):
        base_obs = rng.normal(0.0, 0.5, size=(t_max, 78)).astype(np.float32)
        base_obs[:, 32:64] = 0.0  # clear goal by default
        goal = rng.normal(0.5, 0.2, size=(32,)).astype(np.float32)
        act_seq = rng.integers(0, 7, size=(t_max,), dtype=np.int32)

        reveal_tick = 2 + (i % 2)  # tick 2 or 3
        e_idx, l_idx, n_idx = 3 * i, 3 * i + 1, 3 * i + 2

        # Early: goal always visible
        obs[e_idx] = base_obs
        obs[e_idx, :, 32:64] = goal
        actions[e_idx] = act_seq

        # Late: goal masked before reveal_tick, visible from reveal_tick onward
        obs[l_idx] = base_obs
        obs[l_idx, reveal_tick:, 32:64] = goal
        actions[l_idx] = act_seq

        # Never: goal never visible
        obs[n_idx] = base_obs
        actions[n_idx] = act_seq

    return {"obs": obs, "actions": actions, "valid": valid}


def test_design_scalar_and_batch():
    rng = jax.random.PRNGKey(0)
    st = jax.random.normal(rng, (40,), dtype=jnp.float32)
    obs = jax.random.normal(jax.random.PRNGKey(1), (78,), dtype=jnp.float32)
    act = jnp.int32(3)

    d = state_recovery_fit.design(st, obs, act)
    assert d.shape == (72,)
    assert d.dtype == jnp.float32
    assert jnp.allclose(d[:32], st[:32])
    assert jnp.allclose(d[32:64], obs[32:64])
    assert jnp.allclose(d[64:71], jax.nn.one_hot(3, 7, dtype=jnp.float32))
    assert float(d[71]) == 1.0

    st_b = jnp.stack([st, st * 2.0])
    obs_b = jnp.stack([obs, obs * 0.5])
    act_b = jnp.array([3, 6], dtype=jnp.int32)
    d_b = state_recovery_fit.design(st_b, obs_b, act_b)
    assert d_b.shape == (2, 72)
    assert d_b.dtype == jnp.float32
    assert jnp.allclose(d_b[0], d)
    assert float(d_b[1, 70]) == 1.0


def test_alignment_checks_pass_and_fail():
    batch = _make_triplet_batch(n_triplets=2, t_max=5)
    e_obs = batch["obs"][0::3]
    l_obs = batch["obs"][1::3]
    e_act = batch["actions"][0::3]
    l_act = batch["actions"][1::3]
    reveal = np.array([2, 3], dtype=np.int32)

    state_recovery_fit.assert_triplet_alignment(e_obs, l_obs, e_act, l_act, reveal)

    bad_obs_prefix = l_obs.copy()
    bad_obs_prefix[0, 1, 5] += 1.0
    with pytest.raises(AssertionError, match="obs\\[:32\\] mismatch"):
        state_recovery_fit.assert_triplet_alignment(e_obs, bad_obs_prefix, e_act, l_act, reveal)

    bad_obs_suffix = l_obs.copy()
    bad_obs_suffix[1, 3, 70] += 1.0
    with pytest.raises(AssertionError, match="obs\\[64:\\] mismatch"):
        state_recovery_fit.assert_triplet_alignment(e_obs, bad_obs_suffix, e_act, l_act, reveal)

    bad_act = l_act.copy()
    bad_act[1, 2] = (bad_act[1, 2] + 1) % 7
    with pytest.raises(AssertionError, match="action history mismatch"):
        state_recovery_fit.assert_triplet_alignment(e_obs, l_obs, e_act, bad_act, reveal)


def test_extract_paired_dataset_and_rising_edge_assert():
    batch = _make_triplet_batch(n_triplets=4, t_max=6)
    X, Y, reveal_ticks = state_recovery_fit.extract_paired_dataset(
        {}, {}, {}, jnp.zeros((7, 66), dtype=jnp.float32),
        batch,
        visibility_cell=_MockVisibilityCell,
    )
    assert X.shape == (4, 72)
    assert Y.shape == (4, 32)
    assert X.dtype == jnp.float32
    assert Y.dtype == jnp.float32
    assert np.array_equal(reveal_ticks, np.array([2, 3, 2, 3], dtype=np.int32))
    assert jnp.all(jnp.isfinite(X))
    assert jnp.all(jnp.isfinite(Y))
    assert float(jnp.max(jnp.abs(Y))) > 0.0

    # Zero rising edges on row 0 (goal stays zero on late row).
    bad_batch = _make_triplet_batch(n_triplets=2, t_max=6)
    bad_batch["obs"][1, :, 32:64] = 0.0
    with pytest.raises(AssertionError, match="exactly 1 valid rising tick"):
        state_recovery_fit.extract_paired_dataset(
            {}, {}, {}, jnp.zeros((7, 66), dtype=jnp.float32),
            bad_batch,
            visibility_cell=_MockVisibilityCell,
        )


def test_ridge_fit_and_shuffle_control():
    rng = jax.random.PRNGKey(42)
    X = jax.random.normal(rng, (24, 72), dtype=jnp.float32)
    W_true = jax.random.normal(jax.random.PRNGKey(43), (32, 72), dtype=jnp.float32)
    Y = X @ W_true.T + 0.01 * jax.random.normal(
        jax.random.PRNGKey(44), (24, 32), dtype=jnp.float32
    )

    W = state_recovery_fit.ridge_fit(X, Y, ridge_lambda=0.1)
    expected = jnp.linalg.solve(
        X.T @ X + 0.1 * jnp.eye(72, dtype=jnp.float32), X.T @ Y
    ).T
    assert W.shape == (32, 72)
    assert W.dtype == jnp.float32
    assert jnp.allclose(W, expected, atol=1e-6)

    weights, metrics = state_recovery_fit.fit_policy(X, Y, ridge_lambda=0.1, shuffle_seed=635)
    Y_shuf = jax.random.permutation(jax.random.PRNGKey(635), Y, axis=0)
    expected_shuf = jnp.linalg.solve(
        X.T @ X + 0.1 * jnp.eye(72, dtype=jnp.float32), X.T @ Y_shuf
    ).T
    assert jnp.allclose(weights["normal"], expected, atol=1e-6)
    assert jnp.allclose(weights["shuffled"], expected_shuf, atol=1e-6)
    assert not jnp.allclose(weights["normal"], weights["shuffled"])
    assert metrics["normal"]["n_pairs"] == 24
    assert metrics["shuffled"]["n_pairs"] == 24


def test_run_fit_writes_expected_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    batch = _make_triplet_batch(n_triplets=6, t_max=6)
    read_maps = {name: jnp.zeros((7, 66), dtype=jnp.float32) for name in state_recovery_fit.EXPECTED_POLICIES}

    monkeypatch.setattr(
        state_recovery_fit,
        "_get_visibility_eval",
        lambda: SimpleNamespace(load_fit_read_maps=lambda *a, **kw: read_maps),
    )
    monkeypatch.setattr(
        state_recovery_fit,
        "_get_visibility_fit",
        lambda: SimpleNamespace(load_sources=lambda *a, **kw: ({}, {}, {})),
    )
    monkeypatch.setattr(
        state_recovery_fit,
        "_get_visibility_cell",
        lambda: _MockVisibilityCell,
    )
    monkeypatch.setattr(
        state_recovery_fit,
        "_get_vector_batch",
        lambda: SimpleNamespace(build=lambda seeds: batch),
    )

    out_dir = tmp_path / "resume_out"
    metrics = state_recovery_fit.run_fit("base", "pred", "fit", out_dir, seeds=(635000, 635001))

    assert metrics["experiment_id"] == "J635-resume-fit"
    for arm in ("normal", "shuffled"):
        for name in state_recovery_fit.EXPECTED_POLICIES:
            npz_path = out_dir / arm / f"{name}.npz"
            assert npz_path.is_file()
            with np.load(npz_path, allow_pickle=False) as data:
                assert list(data.files) == ["state_map"]
                arr = data["state_map"]
                assert arr.dtype == np.float32
                assert arr.shape == (32, 72)
                assert np.all(np.isfinite(arr))

    metrics_path = out_dir / "metrics.json"
    assert metrics_path.is_file()
    loaded = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert set(loaded["policies"].keys()) == set(state_recovery_fit.EXPECTED_POLICIES)

    with pytest.raises(FileExistsError):
        state_recovery_fit.run_fit("base", "pred", "fit", out_dir, seeds=(635000, 635001))


def test_ridge_precision_overrides_ambient_default():
    import jax
    import jax.numpy as jnp

    with jax.default_matmul_precision("default"):
        trace = jax.make_jaxpr(state_recovery_fit.ridge_fit)(
            jnp.ones((8, 72)), jnp.ones((8, 32)))
    dots = [eq.params["precision"] for eq in trace.jaxpr.eqns
            if eq.primitive.name == "dot_general"]
    assert dots == [(jax.lax.Precision.HIGHEST,) * 2] * 2
