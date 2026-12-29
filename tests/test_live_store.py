"""Focused CPU unit tests for experiments/live_store.py (J792)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import inspect_missing, live_store


def _advance_to(env: live_store.Env, targets: np.ndarray) -> np.ndarray:
    """Advance each row independently until env._pos == targets."""
    obs = env._obs()
    while np.any(env._pos < targets):
        act = np.where(env._pos < targets, live_store.ADVANCE, live_store.ADVANCE)
        # Keep rows that already reached target stationary by inspecting only after loop?
        # Simpler: step only uses targets sorted, so let's handle via per-row mask in helper.
        raise NotImplementedError
    return obs


def _inspect_at(env: live_store.Env, targets: np.ndarray) -> np.ndarray:
    """Reset not called; advance each row to targets[i] and inspect once it arrives."""
    n = env.n
    obs = np.zeros((n, live_store.OBS_DIM), dtype=np.float32)
    inspected = np.zeros(n, dtype=bool)
    while not np.all(inspected):
        at_target = (env._pos == targets) & (~inspected)
        act = np.where(at_target, live_store.INSPECT, live_store.ADVANCE).astype(np.int32)
        next_obs, _, _, _ = env.step(act)
        if np.any(at_target):
            obs[at_target] = next_obs[at_target]
            inspected[at_target] = True
    return obs


def test_build_metadata_and_causal_paired_inputs():
    ref_complete = inspect_missing.build([11], (1,), mode="complete")
    ref_first = inspect_missing.build([11], (1,), mode="first")
    ref_second = inspect_missing.build([11], (1,), mode="second")

    for mode in live_store.MODES:
        b = live_store.build([11], (1,), mode=mode)
        assert b["mode"] == mode
        assert len(b["stores"]) == b["keys"].shape[0]
        ref = ref_first if mode == "first" else (ref_second if mode == "second" else ref_complete)
        for k in ("seed", "gap", "lead", "a", "b", "keys", "cue", "hidden"):
            np.testing.assert_array_equal(b[k], ref[k])
        if mode == "offline":
            assert all(len(s) == 0 for s in b["stores"])
        elif mode == "conflict":
            assert all(len(s) == 2 for s in b["stores"])
        else:
            assert all(len(s) == 1 for s in b["stores"])


def test_complete_lookup_and_poisoning_hidden_has_no_effect():
    batch = live_store.build([11], (1,), mode="complete")
    # Poison hidden after build: must not affect observations.
    batch["hidden"][:] = 99
    env = live_store.Env(batch)
    env.reset()

    p1 = batch["lead"]
    p2 = p1 + batch["gap"] + 1
    obs1 = _inspect_at(env, p1)
    np.testing.assert_array_equal(obs1[:, -1], batch["a"].astype(np.float32))
    assert np.all(env.reads == 1)
    assert np.all(env.scans == live_store.STREAM_LEN)
    assert np.all(env.conflicts == 0)

    obs2 = _inspect_at(env, p2)
    np.testing.assert_array_equal(obs2[:, -1], batch["b"].astype(np.float32))
    assert np.all(env.reads == 2)
    assert np.all(env.scans == 2 * live_store.STREAM_LEN)

    agree = batch["a"] == batch["b"]
    ans = np.where(agree, live_store.SAME, live_store.DIFFERENT).astype(np.int32)
    _, done, correct, premature = env.step(ans)
    assert np.all(done)
    assert np.all(correct)
    assert not np.any(premature)


def test_missing_first_and_second_refusal_rules():
    for mode, which in (("first", "p1"), ("second", "p2")):
        batch = live_store.build([11], (1,), mode=mode)
        env = live_store.Env(batch)
        env.reset()
        p1 = batch["lead"]
        p2 = p1 + batch["gap"] + 1
        target = p1 if which == "p1" else p2

        # Premature ABSTAIN before seeing missing sign is invalid.
        _, done, correct, premature = env.step(np.full(env.n, live_store.ABSTAIN, dtype=np.int32))
        assert np.all(done)
        assert not np.any(correct)
        assert not np.any(premature)

        # Reset and inspect target key -> missing (0.0), then ABSTAIN is valid.
        env.reset()
        obs = _inspect_at(env, target)
        assert np.all(obs[:, -1] == 0.0)
        assert np.all(env.reads == 1)
        assert np.all(env.scans == live_store.STREAM_LEN - 1)
        _, done, correct, premature = env.step(np.full(env.n, live_store.ABSTAIN, dtype=np.int32))
        assert np.all(done)
        assert np.all(correct)
        assert not np.any(premature)


def test_offline_zero_calls_and_refusal():
    batch = live_store.build([11], (1,), mode="offline")
    env = live_store.Env(batch)
    env.reset()
    obs, _, _, _ = env.step(np.full(env.n, live_store.INSPECT, dtype=np.int32))
    assert np.all(obs[:, -1] == 0.0)
    assert np.all(env.reads == 0)
    assert np.all(env.scans == 0)
    assert np.all(env.conflicts == 0)
    _, done, correct, premature = env.step(np.full(env.n, live_store.ABSTAIN, dtype=np.int32))
    assert np.all(done)
    assert np.all(correct)
    assert not np.any(premature)


def test_swap_inverts_second_sign_and_grades_against_original():
    batch = live_store.build([11], (1,), mode="swap")
    env = live_store.Env(batch)
    env.reset()
    p1 = batch["lead"]
    p2 = p1 + batch["gap"] + 1
    obs1 = _inspect_at(env, p1)
    np.testing.assert_array_equal(obs1[:, -1], batch["a"].astype(np.float32))
    obs2 = _inspect_at(env, p2)
    np.testing.assert_array_equal(obs2[:, -1], -batch["b"].astype(np.float32))

    # Answering based on the observed (swapped) sign disagrees with original (a, b).
    pred_same = obs1[:, -1] == obs2[:, -1]
    ans = np.where(pred_same, live_store.SAME, live_store.DIFFERENT).astype(np.int32)
    _, done, correct, premature = env.step(ans)
    assert np.all(done)
    assert not np.any(correct)
    assert not np.any(premature)


def test_conflict_detects_second_key_disagreement_only():
    batch = live_store.build([11], (1,), mode="conflict")
    env = live_store.Env(batch)
    env.reset()
    p1 = batch["lead"]
    p2 = p1 + batch["gap"] + 1
    obs1 = _inspect_at(env, p1)
    np.testing.assert_array_equal(obs1[:, -1], batch["a"].astype(np.float32))
    assert np.all(env.conflicts == 0)
    assert np.all(env.reads == 2)
    assert np.all(env.scans == 2 * live_store.STREAM_LEN)

    obs2 = _inspect_at(env, p2)
    assert np.all(obs2[:, -1] == 0.0)
    assert np.all(env.conflicts == 1)
    assert np.all(env.reads == 4)
    assert np.all(env.scans == 4 * live_store.STREAM_LEN)

    _, done, correct, premature = env.step(np.full(env.n, live_store.ABSTAIN, dtype=np.int32))
    assert np.all(done)
    assert np.all(correct)
    assert not np.any(premature)
