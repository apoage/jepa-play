"""DEV tests for J330-plan-transplant (CPU DEV seed 1402, mock init seed 17 only)."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import (
    authored_revision,
    memory_fit,
    memory_world,
    plan_transplant,
    revision_world,
)
from jepa_play import read_action

DEV_WORLD_SEED = 1402
DEV_INIT_SEED = 17


def _byte_equal(a: np.ndarray, b: np.ndarray) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def test_arms_and_invalid_arm() -> None:
    assert plan_transplant.ARMS == ("aligned", "transfer", "sham")
    with pytest.raises(ValueError, match="Unknown arm"):
        plan_transplant.initialize(DEV_INIT_SEED, "unknown")


def test_initialize_matches_base_and_untouched_byte_identical() -> None:
    base = memory_fit.init_memory_params(DEV_INIT_SEED)
    authored = authored_revision.build_params()

    aligned = plan_transplant.initialize(DEV_INIT_SEED, "aligned")
    transfer = plan_transplant.initialize(DEV_INIT_SEED, "transfer")
    sham = plan_transplant.initialize(DEV_INIT_SEED, "sham")

    for name in read_action.PARAM_SHAPES:
        assert aligned[name].dtype == jnp.float32
        assert transfer[name].dtype == jnp.float32
        assert sham[name].dtype == jnp.float32
        assert _byte_equal(np.asarray(base[name]), np.asarray(aligned[name]))

    # Action heads and untouched tensors must be byte-identical across all arms.
    for name in ("wa", "ba", "read_w", "read_b"):
        assert _byte_equal(np.asarray(base[name]), np.asarray(transfer[name]))
        assert _byte_equal(np.asarray(base[name]), np.asarray(sham[name]))

    # Check w1/b1: rows in W1_B1_ROWS match authored; all other rows match base.
    w1_rows = set(plan_transplant.W1_B1_ROWS)
    for r in range(read_action.PARAM_SHAPES["w1"][0]):
        if r in w1_rows:
            assert _byte_equal(np.asarray(authored["w1"][r]), np.asarray(transfer["w1"][r]))
            assert _byte_equal(np.asarray(authored["w1"][r]), np.asarray(sham["w1"][r]))
            assert _byte_equal(np.asarray(authored["b1"][r]), np.asarray(transfer["b1"][r]))
            assert _byte_equal(np.asarray(authored["b1"][r]), np.asarray(sham["b1"][r]))
        else:
            assert _byte_equal(np.asarray(base["w1"][r]), np.asarray(transfer["w1"][r]))
            assert _byte_equal(np.asarray(base["w1"][r]), np.asarray(sham["w1"][r]))
            assert _byte_equal(np.asarray(base["b1"][r]), np.asarray(transfer["b1"][r]))
            assert _byte_equal(np.asarray(base["b1"][r]), np.asarray(sham["b1"][r]))

    # Check wz/bz/wh/bh/h0: rows in STATE_ROWS match authored (except sham wz[1, 69]).
    state_rows = set(plan_transplant.STATE_ROWS)
    for name in ("wz", "bz", "wh", "bh", "h0"):
        n_rows = read_action.PARAM_SHAPES[name][0]
        for r in range(n_rows):
            if r in state_rows:
                assert _byte_equal(np.asarray(authored[name][r]), np.asarray(transfer[name][r]))
                if name == "wz" and r == 1:
                    expected_sham = np.array(np.asarray(authored[name][r]), copy=True)
                    expected_sham[69] = np.float32(-expected_sham[69])
                    assert _byte_equal(expected_sham, np.asarray(sham[name][r]))
                else:
                    assert _byte_equal(np.asarray(authored[name][r]), np.asarray(sham[name][r]))
            else:
                assert _byte_equal(np.asarray(base[name][r]), np.asarray(transfer[name][r]))
                assert _byte_equal(np.asarray(base[name][r]), np.asarray(sham[name][r]))


def test_assigned_slot_report() -> None:
    rep = plan_transplant.assigned_slot_report()
    assert rep["total_assigned"] == (
        len(plan_transplant.W1_B1_ROWS) * (read_action.PARAM_SHAPES["w1"][1] + 1)
        + len(plan_transplant.STATE_ROWS) * (
            read_action.PARAM_SHAPES["wz"][1]
            + 1
            + read_action.PARAM_SHAPES["wh"][1]
            + 1
            + 1
        )
    )
    assert rep["total_nonzero_transfer"] > 0
    assert rep["total_nonzero_sham"] == rep["total_nonzero_transfer"]
    assert rep["sham_wz_sham"] == -rep["sham_wz_transfer"]


def _trace_forced_demo(params, d1: int, d2: int, order: int, goal: int, mode: str):
    world = revision_world.make_world(DEV_WORLD_SEED, d1, d2, order, goal, mode)
    demo = revision_world.demo_actions(d1, d2, order, goal, mode)
    env = memory_world.MemoryEnv(world)
    obs = env.reset()
    h = params["h0"]
    h_side_trace = []
    reply_steps = []
    for t, act in enumerate(demo):
        obs_j = jnp.asarray(obs, dtype=jnp.float32)
        if float(obs[read_action.MEM_REPLY_SLOT]) > 0.5:
            reply_steps.append(t)
        out = read_action.step(params, obs_j, h)
        h = out.state
        h_side_trace.append(float(h[authored_revision.H_SIDE]))
        obs, _outcome, done = env.step(int(act))
        if done:
            break
    return h_side_trace, reply_steps


def test_dev_sign_trajectories_and_saturation() -> None:
    transfer = plan_transplant.initialize(DEV_INIT_SEED, "transfer")
    sham = plan_transplant.initialize(DEV_INIT_SEED, "sham")

    max_abs_h_side = 0.0
    for d1 in (1, 2):
        for d2 in (1, 2):
            for order in (0, 1):
                for goal in (0, 1):
                    for mode in ("keep", "flip"):
                        tr_h, reply_steps = _trace_forced_demo(transfer, d1, d2, order, goal, mode)
                        sh_h, _ = _trace_forced_demo(sham, d1, d2, order, goal, mode)

                        # After PREVIEW_1 (t=2), h_side sign reflects initial match.
                        assert tr_h[2] != 0.0
                        assert np.sign(tr_h[2]) == np.sign(sh_h[2])
                        max_abs_h_side = max(max_abs_h_side, abs(tr_h[2]))

                        assert len(reply_steps) == 1
                        rt = reply_steps[0]
                        if mode == "flip":
                            assert np.sign(tr_h[rt]) == -np.sign(tr_h[rt - 1])
                            assert np.sign(sh_h[rt]) == np.sign(sh_h[rt - 1])
                        else:
                            assert np.sign(tr_h[rt]) == np.sign(tr_h[rt - 1])
                            assert np.sign(sh_h[rt]) == np.sign(sh_h[rt - 1])
                        max_abs_h_side = max(max_abs_h_side, abs(tr_h[rt]))

    # Saturation is expected (tanh/sigmoid with K=24.0).
    assert max_abs_h_side > 0.99


def test_no_initial_solved_policy_on_dev() -> None:
    for arm in plan_transplant.ARMS:
        params = plan_transplant.initialize(DEV_INIT_SEED, arm)
        complete_groups = 0
        # Check one representative live group on DEV seed 1402 (d1=1, d2=1).
        all_ok = True
        for order in (0, 1):
            for goal in (0, 1):
                for mode in revision_world.MODES:
                    world = revision_world.make_world(DEV_WORLD_SEED, 1, 1, order, goal, mode)
                    env = memory_world.MemoryEnv(world)
                    obs = env.reset()
                    h = params["h0"]
                    done = False
                    while not done:
                        out = read_action.step(params, jnp.asarray(obs, dtype=jnp.float32), h)
                        h = out.state
                        act = int(jnp.argmax(out.logits))
                        obs, _outcome, done = env.step(act)
                    if mode in ("absent", "offline_uncertain"):
                        ok = env._terminated_by == "ABSTAIN" and env.invalid == 0
                    else:
                        ok = env._terminated_by == "ANSWER" and env.at_goal and env.invalid == 0
                    if not ok:
                        all_ok = False
        if all_ok:
            complete_groups += 1
        assert complete_groups == 0
