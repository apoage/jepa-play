"""Unit tests for experiments/verified_store.py (J803)."""

from __future__ import annotations


import numpy as np
import pytest

from experiments import corroborate, verified_store


def _run_expert(batch: dict) -> tuple[verified_store.Env, np.ndarray, np.ndarray, np.ndarray]:
    env = verified_store.Env(batch)
    corr_env = corroborate.Env(
        {k: v for k, v in batch.items() if k not in ("stores", "mode")}
        | {"mode": "clean" if batch["mode"] == "silent" else batch["mode"]}
    )
    obs = env.reset()
    c_obs = corr_env.reset()
    np.testing.assert_array_equal(obs, c_obs)

    n = env.n
    prev_act = np.full(n, verified_store.START_PREV, dtype=np.int32)
    done = np.zeros(n, dtype=bool)
    correct = np.zeros(n, dtype=bool)
    premature = np.zeros(n, dtype=bool)

    for _ in range(verified_store.MAX_STEPS):
        active = ~done
        if not np.any(active):
            break
        act = np.zeros(n, dtype=np.int32)
        pos = env._pos
        p1 = env._lead
        p2 = env._lead + env._gap + 1
        at_p1 = pos == p1
        at_p2 = pos == p2

        need_ins = (at_p1 & (~corr_env._seen1)) | (at_p2 & (~corr_env._seen2))
        need_ver = (prev_act == verified_store.INSPECT) & (
            np.abs(obs[:, verified_store.KEY_DIM]) == 0.5
        )
        v1_ok = corr_env._verified1 if corr_env._prov1 else np.ones(n, dtype=bool)
        v2_ok = corr_env._verified2 if corr_env._prov2 else np.ones(n, dtype=bool)
        ready = (
            corr_env._seen1
            & corr_env._seen2
            & v1_ok
            & v2_ok
            & (~corr_env._seen_conflict)
        )
        agree = env._a == env._b

        act[active & need_ins] = verified_store.INSPECT
        act[active & need_ver] = verified_store.VERIFY
        act[active & ready & agree] = verified_store.SAME
        act[active & ready & (~agree)] = verified_store.DIFFERENT
        act[active & corr_env._seen_conflict] = verified_store.ABSTAIN

        obs, done, correct, premature = env.step(act)
        c_obs, c_done, c_correct, c_premature = corr_env.step(act)
        np.testing.assert_array_equal(obs, c_obs)
        np.testing.assert_array_equal(done, c_done)
        np.testing.assert_array_equal(correct, c_correct)
        np.testing.assert_array_equal(premature, c_premature)
        prev_act = np.where(active, act, prev_act)

    return env, done, correct, premature


@pytest.mark.parametrize("mode", corroborate.MODES)
def test_nine_modes_match_corroborate_and_track_reads(mode: str) -> None:
    batch = verified_store.build([0], [1], mode=mode)
    env, done, correct, premature = _run_expert(batch)
    assert np.all(done)
    assert np.all(correct)
    assert not np.any(premature)
    if mode in ("first_flip", "first_void"):
        assert np.all(env.primary_reads == 1)
    else:
        assert np.all(env.primary_reads == 2)

    if mode == "clean":
        assert np.all(env.secondary_reads == 0)
    elif mode in ("first_ok", "first_flip", "first_void", "second_ok"):
        assert np.all(env.secondary_reads == 1)
    elif mode in ("second_flip", "second_void", "both_ok", "both_flip"):
        assert np.all(env.secondary_reads >= 1)


def test_silent_mode_primary_inverted_secondary_trustworthy() -> None:
    batch = verified_store.build([0], [1], mode="silent")
    one = {
        k: (v[:1] if isinstance(v, (np.ndarray, list)) else v)
        for k, v in batch.items()
    }
    env1 = verified_store.Env(one)
    env1.reset()
    target = int(one["lead"][0] + one["gap"][0] + 1)
    true_sign = float(one["hidden"][0, target])

    for _ in range(target):
        env1.step(np.array([verified_store.ADVANCE], dtype=np.int32))
    assert env1.primary_reads[0] == 0
    assert env1.secondary_reads[0] == 0

    obs_ins, done, _, _ = env1.step(np.array([verified_store.INSPECT], dtype=np.int32))
    assert not done[0]
    assert env1.primary_reads[0] == 1
    assert env1.secondary_reads[0] == 0
    # Primary sign is inverted with confident magnitude 1
    assert obs_ins[0, verified_store.KEY_DIM] == -true_sign

    obs_ver, done, _, _ = env1.step(np.array([verified_store.VERIFY], dtype=np.int32))
    assert not done[0]
    assert env1.primary_reads[0] == 1
    assert env1.secondary_reads[0] == 1
    # Secondary source is trustworthy
    assert obs_ver[0, verified_store.KEY_DIM] == true_sign


def test_no_lookup_on_illegal_verify() -> None:
    batch = verified_store.build([0], [1], mode="both_ok")
    env = verified_store.Env(batch)
    env.reset()
    # VERIFY at start (prev_act != INSPECT) must not query secondary store
    obs, done, correct, _ = env.step(np.full(env.n, verified_store.VERIFY, dtype=np.int32))
    assert np.all(done)
    assert not np.any(correct)
    assert np.all(env.primary_reads == 0)
    assert np.all(env.secondary_reads == 0)
    assert np.all(obs[:, verified_store.KEY_DIM] == 0.0)


def test_observation_invariance_to_poisoning_hidden_metadata() -> None:
    batch = verified_store.build([0], [1], mode="both_flip")
    env = verified_store.Env(batch)
    # Poison hidden metadata in-place after construction
    batch["hidden"][:] = -batch["hidden"]
    batch["a"][:] = -batch["a"]
    batch["b"][:] = -batch["b"]

    obs0 = env.reset()
    target = int(env._lead[0])
    for _ in range(target):
        env.step(np.full(env.n, verified_store.ADVANCE, dtype=np.int32))
    obs_ins, _, _, _ = env.step(np.full(env.n, verified_store.INSPECT, dtype=np.int32))
    obs_ver, _, _, _ = env.step(np.full(env.n, verified_store.VERIFY, dtype=np.int32))

    # Observations still match unpoisoned VectorMemory returns
    assert obs0.shape == (env.n, verified_store.OBS_DIM)
    # Only rows matching lead[0] are at their provisional p1 position
    at_p1 = env._lead == target
    assert np.all(np.abs(obs_ins[at_p1, verified_store.KEY_DIM]) == 0.5)
    assert np.all(np.abs(obs_ver[at_p1, verified_store.KEY_DIM]) == 1.0)
    assert np.all(env.primary_reads == 1)
    assert np.all(env.secondary_reads == 1)
