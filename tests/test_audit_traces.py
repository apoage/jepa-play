"""CPU unit tests for experiments/audit_traces.py (J839)."""

from __future__ import annotations

import numpy as np

from experiments import audit_traces, corroborate, inspect_missing

EXPECTED_KEYS = {"x", "prev", "actions", "mask", "future", "predict_mask"}


def _world_count(seeds) -> int:
    return corroborate.build(seeds, audit_traces.GAPS, mode="clean")["keys"].shape[0]


def test_shapes_keys_and_dtypes():
    seeds = [0]
    n_world = _world_count(seeds)
    # 7 legacy corroborate + 2 legacy missing + 6 history = 15 blocks
    expected_n = 15 * n_world

    for intervention in (False, True):
        tr = audit_traces.traces(seeds, intervention=intervention)
        assert set(tr.keys()) == EXPECTED_KEYS
        assert tr["x"].shape == (expected_n, 14, corroborate.OBS_DIM)
        assert tr["prev"].shape == (expected_n, 14)
        assert tr["actions"].shape == (expected_n, 14)
        assert tr["mask"].shape == (expected_n, 14)
        assert tr["future"].shape == (expected_n, 14, corroborate.OBS_DIM)
        assert tr["predict_mask"].shape == (expected_n, 14)

        assert tr["x"].dtype == np.float32
        assert tr["future"].dtype == np.float32
        assert tr["prev"].dtype == np.int32
        assert tr["actions"].dtype == np.int32
        assert tr["mask"].dtype == bool
        assert tr["predict_mask"].dtype == bool

        if intervention:
            assert not np.any(tr["mask"])


def test_legacy_padding_and_start_remap():
    seeds = [1]
    n_world = _world_count(seeds)
    tr = audit_traces.traces(seeds, intervention=False)

    # First 7 blocks: corroborate.MODES[:7]
    for i, mode in enumerate(corroborate.MODES[:7]):
        s = slice(i * n_world, (i + 1) * n_world)
        ref = corroborate.expert(corroborate.build(seeds, audit_traces.GAPS, mode=mode), intervention=False)
        np.testing.assert_array_equal(tr["x"][s, :12], ref["x"])
        np.testing.assert_array_equal(tr["x"][s, 12:], 0.0)
        np.testing.assert_array_equal(tr["prev"][s, :12], ref["prev"])
        np.testing.assert_array_equal(tr["prev"][s, 12:], corroborate.START_PREV)
        np.testing.assert_array_equal(tr["mask"][s, 12:], False)
        np.testing.assert_array_equal(tr["predict_mask"][s, 12:], False)

    # Next 2 blocks: inspect_missing ('first', 'second') with START 5 -> 6
    for j, mode in enumerate(("first", "second")):
        idx = 7 + j
        s = slice(idx * n_world, (idx + 1) * n_world)
        ref = inspect_missing.expert(inspect_missing.build(seeds, audit_traces.GAPS, mode=mode), intervention=False)
        assert not np.any(tr["prev"][s] == inspect_missing.START_PREV)
        np.testing.assert_array_equal(tr["prev"][s, 0], corroborate.START_PREV)
        np.testing.assert_array_equal(tr["x"][s, :12], ref["x"])
        np.testing.assert_array_equal(tr["mask"][s, 12:], False)
        np.testing.assert_array_equal(tr["predict_mask"][s, 12:], False)


def test_history_prefix_causality_and_normalization():
    seeds = [2]
    n_world = _world_count(seeds)
    tr = audit_traces.traces(seeds, intervention=False)

    # History blocks start at index 9: ('clean', 'first_ok', 'first_void') x (-1, +1)
    idx = 9
    for mode in ("clean", "first_ok", "first_void"):
        for sign in (-1, 1):
            s = slice(idx * n_world, (idx + 1) * n_world)
            s1 = float(sign)
            s2 = s1 if mode == "clean" else -s1

            # Prefix observations: all zeros except last coord
            np.testing.assert_array_equal(tr["x"][s, 0, :31], 0.0)
            np.testing.assert_array_equal(tr["x"][s, 0, 31], s1)
            np.testing.assert_array_equal(tr["x"][s, 1, :31], 0.0)
            np.testing.assert_array_equal(tr["x"][s, 1, 31], s2)

            # Prefix prev and actions
            np.testing.assert_array_equal(tr["prev"][s, 0], corroborate.START_PREV)
            np.testing.assert_array_equal(tr["prev"][s, 1], corroborate.ADVANCE)
            np.testing.assert_array_equal(tr["prev"][s, 2], corroborate.ADVANCE)
            np.testing.assert_array_equal(tr["actions"][s, :2], corroborate.ADVANCE)

            # Prefix future reflects next visible obs
            np.testing.assert_array_equal(tr["future"][s, 0], tr["x"][s, 1])
            np.testing.assert_array_equal(tr["future"][s, 1], tr["x"][s, 2])
            np.testing.assert_array_equal(tr["predict_mask"][s, :2], True)
            np.testing.assert_array_equal(tr["mask"][s, :2], True)

            # Normalized replies in body: only {-1, 0, +1}
            vals_x = set(np.unique(tr["x"][s, 2:, 31]).tolist())
            vals_f = set(np.unique(tr["future"][s, 2:, 31]).tolist())
            assert vals_x.issubset({-1.0, 0.0, 1.0})
            assert vals_f.issubset({-1.0, 0.0, 1.0})

            idx += 1

    assert idx == 15


def test_matching_prefix_pairs():
    seeds = [3]
    n_world = _world_count(seeds)
    tr = audit_traces.traces(seeds, intervention=False)

    # Blocks 9..14:
    # 9: (clean, -1), 10: (clean, +1)
    # 11: (first_ok, -1), 12: (first_ok, +1)
    # 13: (first_void, -1), 14: (first_void, +1)
    for b_neg, b_pos in ((9, 10), (11, 12), (13, 14)):
        sn = slice(b_neg * n_world, (b_neg + 1) * n_world)
        sp = slice(b_pos * n_world, (b_pos + 1) * n_world)
        # Opposite audit signs in prefix
        np.testing.assert_array_equal(tr["x"][sn, :2, 31], -tr["x"][sp, :2, 31])
        # Identical bodies (ticks 2..13)
        np.testing.assert_array_equal(tr["x"][sn, 2:], tr["x"][sp, 2:])
        np.testing.assert_array_equal(tr["actions"][sn, 2:], tr["actions"][sp, 2:])
        np.testing.assert_array_equal(tr["mask"][sn, 2:], tr["mask"][sp, 2:])
        np.testing.assert_array_equal(tr["future"][sn, 2:], tr["future"][sp, 2:])
        np.testing.assert_array_equal(tr["predict_mask"][sn, 2:], tr["predict_mask"][sp, 2:])
