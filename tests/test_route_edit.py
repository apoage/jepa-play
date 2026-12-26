"""Focused unit tests for J304-route-edit (DEV seed 1402 and mock arrays only)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import branch_env as j257
from experiments import control_traces as j264
from experiments import memory_fit as j295
from experiments import memory_world
from experiments import route_edit
from jepa_play import read_action


def _init_mock_params(seed: int = 1402):
    return j295.init_memory_params(seed)


def _mock_batch(n_eps: int = 4, seq_len: int = 6, seed: int = 1402) -> j264.TrainingBatch:
    rng = np.random.default_rng(seed)
    obs = rng.normal(0.0, 0.2, size=(n_eps, seq_len, read_action.OBS_DIM)).astype(np.float32)
    valid = np.zeros((n_eps, seq_len), dtype=bool)
    valid[:, : seq_len - 1] = True
    valid[0, :2] = True
    valid[0, 2:] = False
    actions = np.zeros((n_eps, seq_len), dtype=np.int32)
    next_obs = np.zeros_like(obs)
    predict = np.zeros_like(valid)
    groups = np.arange(n_eps, dtype=np.int32)
    return j264.TrainingBatch(
        observations=obs,
        actions=actions,
        valid=valid,
        next_observations=next_obs,
        predict=predict,
        groups=groups,
    )


def test_fork_targets_hinge_and_sign():
    logits = jnp.zeros((4, read_action.NUM_ACTIONS), dtype=jnp.float32)
    # D = logit1 - logit0 = [-2.0, 0.0, 0.5, 2.0]
    logits = logits.at[0, route_edit.INSPECT_1].set(-2.0)
    logits = logits.at[1, route_edit.INSPECT_1].set(0.0)
    logits = logits.at[2, route_edit.INSPECT_1].set(0.5)
    logits = logits.at[3, route_edit.INSPECT_1].set(2.0)
    y = jnp.asarray([-1.0, 1.0, 1.0, 1.0], dtype=jnp.float32)

    t = route_edit.fork_targets(logits, y)
    # y*D = [2.0, 0.0, 0.5, 2.0] -> max(0, 1 - y*D) = [0.0, 1.0, 0.5, 0.0]
    expected = jnp.asarray([0.0, 1.0, 0.5, 0.0], dtype=jnp.float32)
    np.testing.assert_allclose(np.asarray(t), np.asarray(expected), atol=1e-6)


def test_solve_linear_and_constant_match_analytic():
    rng = np.random.default_rng(1402)
    n_f, n_r = 16, 24
    s_f = rng.normal(0.0, 0.5, size=(n_f, read_action.STATE_DIM)).astype(np.float32)
    s_r = rng.normal(0.0, 0.5, size=(n_r, read_action.STATE_DIM)).astype(np.float32)
    logits_f = rng.normal(0.0, 0.5, size=(n_f, read_action.NUM_ACTIONS)).astype(np.float32)
    y_f = rng.choice([-1.0, 1.0], size=(n_f,)).astype(np.float32)
    reg = 0.001

    delta = route_edit.solve_linear_delta(
        jnp.asarray(s_f), jnp.asarray(logits_f), jnp.asarray(y_f), jnp.asarray(s_r), reg=reg
    )
    delta_c = route_edit.solve_constant_delta(
        jnp.asarray(logits_f), jnp.asarray(y_f), reg=reg
    )

    # Analytic float64 reference.
    v_f = np.concatenate([s_f.astype(np.float64), np.ones((n_f, 1))], axis=1)
    v_r = np.concatenate([s_r.astype(np.float64), np.ones((n_r, 1))], axis=1)
    d_f = logits_f[:, route_edit.INSPECT_1].astype(np.float64) - logits_f[:, route_edit.INSPECT_0].astype(np.float64)
    t_f = y_f.astype(np.float64) * np.maximum(0.0, 1.0 - y_f.astype(np.float64) * d_f)
    dim = read_action.STATE_DIM + 1
    mat = (v_f.T @ v_f) / n_f + (v_r.T @ v_r) / n_r + reg * np.eye(dim)
    rhs = (v_f.T @ t_f) / n_f
    ref = np.linalg.solve(mat, rhs)
    np.testing.assert_allclose(np.asarray(delta), ref, rtol=1e-4, atol=1e-5)

    # Constant intercept only.
    ref_c = np.zeros(dim, dtype=np.float64)
    ref_c[-1] = np.mean(t_f) / (2.0 + reg)
    np.testing.assert_allclose(np.asarray(delta_c), ref_c, rtol=1e-5, atol=1e-6)
    assert np.all(np.asarray(delta_c[:-1]) == 0.0)


def test_apply_delta_isolation_and_logit_shift():
    params = _init_mock_params(1402)
    fp_before = read_action.param_fingerprint(params)

    rng = np.random.default_rng(1402)
    delta = jnp.asarray(rng.normal(0.0, 0.1, size=(read_action.STATE_DIM + 1,)), dtype=jnp.float32)
    edited = route_edit.apply_delta(params, delta)

    # Input params untouched.
    assert read_action.param_fingerprint(params) == fp_before

    # Only wa/ba rows INSPECT_0, INSPECT_1 changed.
    for key in params:
        src = np.asarray(params[key], dtype=np.float32)
        dst = np.asarray(edited[key], dtype=np.float32)
        if key == "wa":
            diff = dst - src
            for row in range(diff.shape[0]):
                if row not in (route_edit.INSPECT_0, route_edit.INSPECT_1):
                    assert np.all(diff[row] == 0.0)
            np.testing.assert_allclose(diff[route_edit.INSPECT_1], 0.5 * np.asarray(delta[:-1]), atol=1e-6)
            np.testing.assert_allclose(diff[route_edit.INSPECT_0], -0.5 * np.asarray(delta[:-1]), atol=1e-6)
        elif key == "ba":
            diff = dst - src
            for row in range(diff.shape[0]):
                if row not in (route_edit.INSPECT_0, route_edit.INSPECT_1):
                    assert diff[row] == 0.0
            np.testing.assert_allclose(diff[route_edit.INSPECT_1], 0.5 * float(delta[-1]), atol=1e-6)
            np.testing.assert_allclose(diff[route_edit.INSPECT_0], -0.5 * float(delta[-1]), atol=1e-6)
        else:
            assert np.array_equal(src, dst)

    # Verify D_new - D_old == v.delta on a test observation.
    obs = jnp.asarray(rng.normal(0.0, 0.1, size=(read_action.OBS_DIM,)), dtype=jnp.float32)
    h0 = params["h0"]
    out_orig = read_action.step(params, obs, h0)
    out_edit = read_action.step(edited, obs, h0)
    np.testing.assert_array_equal(np.asarray(out_orig.state), np.asarray(out_edit.state))

    d_orig = float(out_orig.logits[route_edit.INSPECT_1] - out_orig.logits[route_edit.INSPECT_0])
    d_edit = float(out_edit.logits[route_edit.INSPECT_1] - out_edit.logits[route_edit.INSPECT_0])
    v = np.concatenate([np.asarray(out_orig.state), [1.0]])
    expected_shift = float(v @ np.asarray(delta))
    np.testing.assert_allclose(d_edit - d_orig, expected_shift, atol=1e-5)


def test_nonfinite_guards():
    params = _init_mock_params(1402)
    bad_states = jnp.full((2, read_action.STATE_DIM), jnp.nan, dtype=jnp.float32)
    good_states = jnp.zeros((2, read_action.STATE_DIM), dtype=jnp.float32)
    good_logits = jnp.zeros((2, read_action.NUM_ACTIONS), dtype=jnp.float32)
    good_y = jnp.asarray([-1.0, 1.0], dtype=jnp.float32)

    with pytest.raises(ValueError, match="Non-finite"):
        route_edit.make_design_matrix(bad_states)
    with pytest.raises(ValueError, match="Non-finite"):
        route_edit.fork_targets(good_logits.at[0, 0].set(jnp.inf), good_y)
    with pytest.raises(ValueError, match="Non-finite"):
        route_edit.solve_linear_delta(bad_states, good_logits, good_y, good_states)
    with pytest.raises(ValueError, match="Non-finite"):
        route_edit.apply_delta(params, jnp.full((read_action.STATE_DIM + 1,), jnp.nan, dtype=jnp.float32))


def test_fork_block_step_indexing_matches_manual_step():
    params = _init_mock_params(1402)
    states_f, logits_f, y_f = route_edit.build_fork_block(
        params,
        seeds=(1402,),
        delays=(1, 2),
        orders=(0, 1),
        goals=(0, 1),
        modes=("offline_complete",),
    )
    assert states_f.shape == (8, read_action.STATE_DIM)
    assert logits_f.shape == (8, read_action.NUM_ACTIONS)
    assert y_f.shape == (8,)

    # Manually step seed=1402, delay=1, order=0, goal=0, offline_complete.
    world = memory_world.make_world(1402, delay=1, order=0, goal=0, mode="offline_complete")
    env = memory_world.MemoryEnv(world)
    state = params["h0"]
    obs = env.reset()
    out = read_action.step(params, jnp.asarray(obs), state)
    state = out.state
    for _ in range(3 + 1):
        obs, _outcome, done = env.step(int(j257.INSPECT_0))
        assert not done
        out = read_action.step(params, jnp.asarray(obs), state)
        state = out.state

    np.testing.assert_allclose(np.asarray(states_f[0]), np.asarray(state), atol=1e-6)
    np.testing.assert_allclose(np.asarray(logits_f[0]), np.asarray(out.logits), atol=1e-6)
    p0_matches = np.allclose(world.node_vecs[memory_world.PREVIEW_0_ID], world.goal_vec, atol=1e-5)
    assert float(y_f[0]) == (-1.0 if p0_matches else 1.0)


def test_calibrate_returns_four_isolated_arms():
    params = _init_mock_params(1402)
    batch = _mock_batch()
    arms = route_edit.calibrate(
        params,
        batch=batch,
        seeds=(1402,),
        delays=(1,),
        orders=(0, 1),
        goals=(0, 1),
        modes=("offline_complete", "online_complete"),
        chunk_size=2,
    )
    assert set(arms.keys()) == {"original", "linear", "constant", "reverse"}
    for name, arm in arms.items():
        read_action.validate_params(arm)
        assert set(arm.keys()) == set(params.keys())
        for k in params:
            if k in ("wa", "ba"):
                continue
            assert np.array_equal(np.asarray(arm[k]), np.asarray(params[k])), f"{name}.{k} changed"

    # Reverse negates the linear edit exactly.
    for k in ("wa", "ba"):
        d_lin = np.asarray(arms["linear"][k]) - np.asarray(arms["original"][k])
        d_rev = np.asarray(arms["reverse"][k]) - np.asarray(arms["original"][k])
        np.testing.assert_allclose(d_rev, -d_lin, atol=1e-6)

    # Constant arm does not touch wa.
    assert np.array_equal(np.asarray(arms["constant"]["wa"]), np.asarray(arms["original"]["wa"]))


def test_real_arms_in_closed_loop(tmp_path):
    from experiments import edit_rollout

    batch = _mock_batch()
    result = edit_rollout.run_evaluation(
        {1402: _init_mock_params()}, tmp_path / "smoke", seeds=(1402,),
        legacy_seed=1402, legacy_count=2,
        calibrate_fn=lambda p: route_edit.calibrate(p, batch=batch, seeds=(1402,)),
    )
    fit = result["per_fit"]["1402"]
    for arm in edit_rollout.ARMS:
        assert len(fit["legacy"][arm]["rows"]) == 2
        assert all(t["episodes_total"] == 28 for t in fit["totals"][arm].values())
