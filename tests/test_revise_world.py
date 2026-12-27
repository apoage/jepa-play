"""DEV tests for experiments/revise_world.py (J394)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import branch_env as be
from experiments import revise_world as rw

DEV_SEED = 1402
DEV_N = 2
DEV_DELAYS = (1, 2)


def test_cases_order_and_count() -> None:
    items = list(rw.cases(seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS))
    keys = [k for k, _ in items]
    assert len(keys) == DEV_N * len(DEV_DELAYS) * 2 * 3
    assert keys == sorted(keys)
    assert keys[0] == (0, 1, 0, 0)
    assert keys[-1] == (1, 2, 1, 2)


def test_expert_actions_lengths_and_ops() -> None:
    for d in (1, 2, 3):
        for s in (0, 1):
            a_dir = rw.expert_actions(d, s, rw.KIND_DIRECT)
            a_sw = rw.expert_actions(d, s, rw.KIND_SWITCH)
            a_gap = rw.expert_actions(d, s, rw.KIND_GAP)

            assert len(a_dir) == d + 5
            assert len(a_sw) == d + 7
            assert len(a_gap) == d + 7

            assert a_dir[: d + 2] == (be.INSPECT_0,) * (d + 2)
            assert a_dir[d + 2] == be.SAVE
            assert a_dir[d + 3] == 1 + s
            assert a_dir[d + 4] == be.ANSWER

            assert a_sw[: d + 4] == a_dir[: d + 4]
            assert a_sw[d + 4] == be.RETURN
            assert a_sw[d + 5] == 2 - s
            assert a_sw[d + 6] == be.ANSWER

            assert a_gap[: d + 6] == a_sw[: d + 6]
            assert a_gap[d + 6] == be.ABSTAIN


def test_world_invariants_and_non_aliasing() -> None:
    by_key = dict(rw.cases(seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS))
    for i in range(DEV_N):
        for d in DEV_DELAYS:
            fork = rw.fork_node_for_delay(d)
            leaf_0 = fork + 1
            leaf_1 = fork + 2
            for s in (0, 1):
                w_dir = by_key[(i, d, s, rw.KIND_DIRECT)]
                w_sw = by_key[(i, d, s, rw.KIND_SWITCH)]
                w_gap = by_key[(i, d, s, rw.KIND_GAP)]

                assert w_dir.winning_side == s
                assert w_sw.winning_side == 1 - s
                assert w_sw.goal_node_id == (leaf_0 if (1 - s) == 0 else leaf_1)
                assert w_gap.is_complete is False
                assert w_gap.goal_node_id is None
                assert w_gap.hidden_edge == (fork, 1 - s)
                assert (fork, 1 - s) not in w_gap.edges
                assert (fork, s) in w_gap.edges

                # Only the two leaf vectors are swapped.
                assert np.array_equal(w_sw.node_vecs[leaf_0], w_dir.node_vecs[leaf_1])
                assert np.array_equal(w_sw.node_vecs[leaf_1], w_dir.node_vecs[leaf_0])
                for nid in w_dir.node_vecs:
                    if nid not in (leaf_0, leaf_1):
                        assert np.array_equal(w_sw.node_vecs[nid], w_dir.node_vecs[nid])

                # Non-aliasing: dicts and leaf arrays are distinct objects.
                assert w_sw.node_vecs is not w_dir.node_vecs
                assert w_sw.node_vecs[leaf_0] is not w_dir.node_vecs[leaf_1]
                assert w_sw.edges is not w_dir.edges
                assert w_sw.goal_vec is not w_dir.goal_vec


def test_expert_inputs_matched_prefixes_and_identities() -> None:
    by_key = dict(rw.cases(seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS))
    inp = {k: rw.expert_inputs(k, w) for k, w in by_key.items()}

    for k, arr in inp.items():
        _i, d, s, kind = k
        assert arr.dtype == np.float32
        assert arr.shape == (len(rw.expert_actions(d, s, kind)), rw.PACK_DIM)

    for i in range(DEV_N):
        for d in DEV_DELAYS:
            # All three kinds share the same first fork input across s.
            fork_inputs = [
                inp[(i, d, s, kind)][d + 2]
                for s in (0, 1)
                for kind in rw.KINDS
            ]
            for fvec in fork_inputs[1:]:
                assert np.array_equal(fork_inputs[0], fvec)

            for s in (0, 1):
                a_dir = inp[(i, d, s, rw.KIND_DIRECT)]
                a_sw = inp[(i, d, s, rw.KIND_SWITCH)]
                a_gap = inp[(i, d, s, rw.KIND_GAP)]

                # Same packed prefix through tentative inspection action across kinds (0..d+3 inclusive).
                assert np.array_equal(a_dir[: d + 4], a_sw[: d + 4])
                assert np.array_equal(a_dir[: d + 4], a_gap[: d + 4])
                assert not np.array_equal(a_dir[d + 4], a_sw[d + 4])

                # Gap and switch identical through opposite inspection (0..d+5 inclusive).
                assert np.array_equal(a_sw[: d + 6], a_gap[: d + 6])
                assert not np.array_equal(a_sw[d + 6], a_gap[d + 6])

                # SAVED (d+3) and RESTORED (d+5) packed exactly identical.
                assert np.array_equal(a_sw[d + 3], a_sw[d + 5])
                assert np.array_equal(a_gap[d + 3], a_gap[d + 5])


def test_training_batch_schema_and_padding() -> None:
    batch = rw.training_batch(seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS)
    expected_n = DEV_N * len(DEV_DELAYS) * 2 * 3

    assert set(batch.keys()) == {"obs", "actions", "valid", "reset", "keys"}
    assert batch["obs"].dtype == np.float32
    assert batch["obs"].shape == (expected_n, rw.TRAIN_MAX_LEN, rw.PACK_DIM)
    assert batch["actions"].dtype == np.int32
    assert batch["actions"].shape == (expected_n, rw.TRAIN_MAX_LEN)
    assert batch["valid"].dtype == bool
    assert batch["valid"].shape == (expected_n, rw.TRAIN_MAX_LEN)
    assert batch["reset"].dtype == bool
    assert batch["reset"].shape == (expected_n, rw.TRAIN_MAX_LEN)
    assert not batch["reset"].any()
    assert batch["keys"].dtype == np.int32
    assert batch["keys"].shape == (expected_n, 7)

    for row in range(expected_n):
        i, d, compat, s, kind, z0, z1 = batch["keys"][row].tolist()
        assert (compat, z0, z1) == (1, 0, 0)
        acts = rw.expert_actions(d, s, kind)
        length = len(acts)
        assert batch["valid"][row, :length].all()
        assert not batch["valid"][row, length:].any()
        assert batch["actions"][row, :length].tolist() == list(acts)
        if length < rw.TRAIN_MAX_LEN:
            assert np.all(batch["actions"][row, length:] == 0)
            assert np.all(batch["obs"][row, length:] == 0.0)


def test_validation_errors() -> None:
    with pytest.raises(ValueError):
        rw.expert_actions(0, 0, 0)
    with pytest.raises(ValueError):
        rw.expert_actions(1, 2, 0)
    with pytest.raises(ValueError):
        rw.expert_actions(1, 0, 3)
    with pytest.raises(ValueError):
        list(rw.cases(DEV_SEED, 0, DEV_DELAYS))
    with pytest.raises(ValueError):
        list(rw.cases(DEV_SEED, 1, ()))
