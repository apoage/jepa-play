"""CPU fixtures for experiments.corroborate."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import corroborate, inspect_missing, inspect_world


def _replay(batch: dict[str, np.ndarray], trace: dict[str, np.ndarray]):
    env = corroborate.Env(batch)
    env.reset()
    n = env.n
    done = np.zeros(n, dtype=bool)
    correct = np.zeros(n, dtype=bool)
    premature = np.zeros(n, dtype=bool)
    for t in range(corroborate.MAX_STEPS):
        active = ~done
        if not np.any(active):
            break
        acts = trace["actions"][:, t]
        _, d, c, p = env.step(acts)
        done |= d
        correct = c
        premature = p
    return env, done, correct, premature


def test_modes_and_constants():
    assert corroborate.MODES == (
        "clean",
        "first_ok",
        "first_flip",
        "first_void",
        "second_ok",
        "second_flip",
        "second_void",
        "both_ok",
        "both_flip",
    )
    assert corroborate.ADVANCE == 0
    assert corroborate.INSPECT == 1
    assert corroborate.SAME == 2
    assert corroborate.DIFFERENT == 3
    assert corroborate.ABSTAIN == 4
    assert corroborate.VERIFY == 5
    assert corroborate.START_PREV == 6
    assert corroborate.MAX_STEPS == 12
    assert corroborate.MAX_INSPECTIONS == 2
    assert corroborate.MAX_VERIFICATIONS == 2


def test_build_matches_inspect_world():
    base = inspect_world.build([11, 12], [1, 2])
    batch = corroborate.build([11, 12], [1, 2], mode="first_flip")
    assert batch["mode"] == "first_flip"
    for k in base:
        np.testing.assert_array_equal(batch[k], base[k])
    with pytest.raises(ValueError):
        corroborate.build([11], [1], mode="unknown")


def test_expert_all_modes_and_gaps_minimal():
    expected_keys = {"x", "prev", "actions", "mask", "future", "predict_mask"}
    for mode in corroborate.MODES:
        batch = corroborate.build([797500], [1, 2, 4], mode=mode)
        trace = corroborate.expert(batch)
        assert set(trace.keys()) == expected_keys
        env, done, correct, premature = _replay(batch, trace)
        assert np.all(done), f"not all done for mode={mode}"
        assert np.all(correct), f"not all correct for mode={mode}"
        assert not np.any(premature), f"premature answer for mode={mode}"

        # Minimal INSPECT and VERIFY counts
        ins_counts = np.sum(
            (trace["actions"] == corroborate.INSPECT) & trace["mask"], axis=1
        )
        ver_counts = np.sum(
            (trace["actions"] == corroborate.VERIFY) & trace["mask"], axis=1
        )
        if mode == "clean":
            assert np.all(ins_counts == 2)
            assert np.all(ver_counts == 0)
        elif mode in ("first_ok", "second_ok"):
            assert np.all(ins_counts == 2)
            assert np.all(ver_counts == 1)
        elif mode in ("first_flip", "first_void"):
            assert np.all(ins_counts == 1)
            assert np.all(ver_counts == 1)
        elif mode in ("second_flip", "second_void"):
            assert np.all(ins_counts == 2)
            assert np.all(ver_counts == 1)
        elif mode in ("both_ok", "both_flip"):
            assert np.all(ins_counts == 2)
            assert np.all(ver_counts == 2)


def test_obs_scaling_and_verify_replies():
    # Use a single row with lead=0, gap=1 -> p1=0, p2=2
    for mode in corroborate.MODES:
        batch = corroborate.build([1], [1], mode=mode)
        env = corroborate.Env(batch)
        obs = env.reset()
        assert obs.shape == (env.n, 32)
        assert obs.dtype == np.float32
        assert np.all(obs[:, 31] == 0.0)

        a = batch["a"].astype(np.float32)
        # Inspect p1=0 (row 0 has lead=0)
        obs, done, _, _ = env.step(np.full(env.n, corroborate.INSPECT, dtype=np.int32))
        assert not done[0]
        prov1 = mode in ("first_ok", "first_flip", "first_void", "both_ok", "both_flip")
        assert obs[0, 31] == (0.5 * a[0] if prov1 else a[0])

        # Verify immediately after inspect (valid even for trusted 'clean')
        obs, done, _, _ = env.step(np.full(env.n, corroborate.VERIFY, dtype=np.int32))
        assert not done[0]
        if mode == "first_flip":
            assert obs[0, 31] == -a[0]
        elif mode == "first_void":
            assert obs[0, 31] == 0.0
        else:
            # Includes both_flip (flips SECOND only!)
            assert obs[0, 31] == a[0]


def test_both_flip_flips_second_only():
    batch = corroborate.build([1], [1], mode="both_flip")
    env = corroborate.Env(batch)
    env.reset()
    a0 = float(batch["a"][0])
    b0 = float(batch["b"][0])
    # p1=0, p2=2 for row 0
    obs, done, _, _ = env.step(np.full(env.n, corroborate.INSPECT, dtype=np.int32))
    assert obs[0, 31] == 0.5 * a0
    obs, done, _, _ = env.step(np.full(env.n, corroborate.VERIFY, dtype=np.int32))
    assert obs[0, 31] == a0
    env.step(np.full(env.n, corroborate.ADVANCE, dtype=np.int32))
    env.step(np.full(env.n, corroborate.ADVANCE, dtype=np.int32))
    obs, done, _, _ = env.step(np.full(env.n, corroborate.INSPECT, dtype=np.int32))
    assert obs[0, 31] == 0.5 * b0
    obs, done, _, _ = env.step(np.full(env.n, corroborate.VERIFY, dtype=np.int32))
    assert obs[0, 31] == -b0
    # Answering after conflict is premature & incorrect
    _, done, correct, premature = env.step(np.full(env.n, corroborate.SAME, dtype=np.int32))
    assert done[0] and not correct[0] and premature[0]


def test_verify_without_preceding_inspect_invalid():
    batch = corroborate.build([1], [1], mode="clean")
    env = corroborate.Env(batch)
    env.reset()
    _, done, correct, _ = env.step(np.full(env.n, corroborate.VERIFY, dtype=np.int32))
    assert np.all(done)
    assert not np.any(correct)


def test_third_inspect_and_third_verify_invalid():
    batch = corroborate.build([1], [1], mode="clean")
    env = corroborate.Env(batch)
    env.reset()
    ins = np.full(env.n, corroborate.INSPECT, dtype=np.int32)
    env.step(ins)
    env.step(ins)
    _, done, correct, _ = env.step(ins)
    assert np.all(done)
    assert not np.any(correct)

    env.reset()
    ver = np.full(env.n, corroborate.VERIFY, dtype=np.int32)
    env.step(ins)
    env.step(ver)
    env.step(ins)
    env.step(ver)
    # 5th step can't even legally verify without a 3rd inspect, which already fails
    _, done, correct, _ = env.step(ins)
    assert np.all(done)
    assert not np.any(correct)


def test_abstain_only_valid_after_conflict_or_void():
    batch = corroborate.build([1], [1], mode="clean")
    env = corroborate.Env(batch)
    env.reset()
    _, done, correct, premature = env.step(np.full(env.n, corroborate.ABSTAIN, dtype=np.int32))
    assert np.all(done)
    assert not np.any(correct)
    assert not np.any(premature)


def test_paired_prefixes_before_first_divergence():
    b_ok = corroborate.build([797500], [1], mode="first_ok")
    b_flip = corroborate.build([797500], [1], mode="first_flip")
    b_void = corroborate.build([797500], [1], mode="first_void")
    t_ok = corroborate.expert(b_ok)
    t_flip = corroborate.expert(b_flip)
    t_void = corroborate.expert(b_void)

    for i in range(t_ok["actions"].shape[0]):
        # First divergence in obs occurs right after VERIFY step
        ver_t = int(np.where(t_ok["actions"][i] == corroborate.VERIFY)[0][0])
        np.testing.assert_array_equal(
            t_ok["actions"][i, : ver_t + 1], t_flip["actions"][i, : ver_t + 1]
        )
        np.testing.assert_array_equal(
            t_ok["actions"][i, : ver_t + 1], t_void["actions"][i, : ver_t + 1]
        )
        np.testing.assert_array_equal(
            t_ok["x"][i, : ver_t + 1], t_flip["x"][i, : ver_t + 1]
        )
        np.testing.assert_array_equal(
            t_ok["x"][i, : ver_t + 1], t_void["x"][i, : ver_t + 1]
        )


def test_tick_12_terminal_command_processed_before_timeout():
    batch = corroborate.build([797500], [4], mode="both_ok")
    trace = corroborate.expert(batch)
    # lead=2, gap=4 rows finish on tick 12 (index 11)
    max_lead = batch["lead"] == 2
    assert np.any(max_lead)
    assert np.all(trace["mask"][max_lead, 11])
    _, done, correct, premature = _replay(batch, trace)
    assert np.all(done[max_lead])
    assert np.all(correct[max_lead])
    assert not np.any(premature[max_lead])
