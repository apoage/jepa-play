"""Tests for J400-evidence-batch (DEV seed=1402, n=2 only)."""

from __future__ import annotations


import numpy as np
import pytest

from experiments import evidence_batch as eb

DEV_SEED = 1402
DEV_N = 2


def _make_pair(seed: int = DEV_SEED, n: int = DEV_N):
    compose = eb.training_batch("compose", seed=seed, n=n)
    covered = eb.training_batch("covered", seed=seed, n=n)
    return compose, covered


def _clone(batch):
    return {k: v.copy() for k, v in batch.items()}


def test_schema_and_pair_validation_dev():
    compose, covered = _make_pair()
    expected_count = DEV_N * len(eb.TRAIN_DELAYS) * 2 * len(eb.SLOTS)
    assert compose["obs"].shape == (expected_count, 9, 78)
    assert compose["obs"].dtype == np.float32
    assert compose["actions"].shape == (expected_count, 9)
    assert compose["actions"].dtype == np.int32
    assert compose["valid"].shape == (expected_count, 9)
    assert compose["valid"].dtype == bool
    assert compose["reset"].shape == (expected_count, 9)
    assert compose["reset"].dtype == bool
    assert not np.any(compose["reset"])
    assert compose["keys"].shape == (expected_count, 7)
    assert compose["keys"].dtype == np.int32

    eb.validate_pair(compose, covered)


def test_compose_has_zero_double_missing_and_covered_is_balanced():
    compose, covered = _make_pair()
    k2_counts = {}
    k1_counts = {}

    for row in range(compose["obs"].shape[0]):
        i, d, c2, s, slot, c5, c6 = (int(x) for x in compose["keys"][row])
        assert (c2, c5, c6) == (1, 0, 0)
        if slot != 3:
            assert np.array_equal(compose["obs"][row], covered["obs"][row])
            assert np.array_equal(compose["actions"][row], covered["actions"][row])
            continue

        length = int(np.sum(compose["valid"][row]))
        last = length - 1
        prev = last - 1
        # Compose has zero double-missing examples.
        assert int(compose["actions"][row, last]) == eb.ACTION_ANSWER
        assert not np.array_equal(compose["obs"][row, prev], compose["obs"][row, last])
        # Prefix matches identically.
        assert np.array_equal(compose["obs"][row, :last], covered["obs"][row, :last])
        assert np.array_equal(compose["actions"][row, :last], covered["actions"][row, :last])

        if (i + s + d) % 2 == 0:
            assert int(covered["actions"][row, last]) == eb.ACTION_ABSTAIN
            assert np.array_equal(covered["obs"][row, prev], covered["obs"][row, last])
            k2_counts[(d, s)] = k2_counts.get((d, s), 0) + 1
        else:
            assert int(covered["actions"][row, last]) == eb.ACTION_ANSWER
            assert np.array_equal(compose["obs"][row], covered["obs"][row])
            k1_counts[(d, s)] = k1_counts.get((d, s), 0) + 1

    for d in eb.TRAIN_DELAYS:
        for s in (0, 1):
            assert k2_counts[(d, s)] == k1_counts[(d, s)] == 1


def test_validate_pair_rejects_leaks_and_mismatches():
    compose, covered = _make_pair()

    # Find first substituted slot 3 row.
    sub_row = next(
        r
        for r in range(compose["obs"].shape[0])
        if int(compose["keys"][r, 4]) == 3
        and (int(compose["keys"][r, 0]) + int(compose["keys"][r, 3]) + int(compose["keys"][r, 1])) % 2 == 0
    )
    last = int(np.sum(compose["valid"][sub_row])) - 1

    # Leak k2 action into compose.
    bad_c = _clone(compose)
    bad_c["actions"][sub_row, last] = eb.ACTION_ABSTAIN
    with pytest.raises(ValueError, match="Leak in compose"):
        eb.validate_pair(bad_c, covered)

    # Leak k2 frame into compose.
    bad_c = _clone(compose)
    bad_c["obs"][sub_row, last] = bad_c["obs"][sub_row, last - 1]
    with pytest.raises(ValueError, match="Double-missing input leak"):
        eb.validate_pair(bad_c, covered)

    # Prefix mismatch in covered.
    bad_v = _clone(covered)
    bad_v["obs"][sub_row, 0, 0] += 1.0
    with pytest.raises(ValueError, match="prefix obs mismatch"):
        eb.validate_pair(compose, bad_v)

    # Revise slot mismatch.
    bad_v = _clone(covered)
    bad_v["actions"][0, 0] = 5
    with pytest.raises(ValueError, match="revise slot"):
        eb.validate_pair(compose, bad_v)

    # Non-zero padding.
    bad_v = _clone(covered)
    bad_v["obs"][0, -1, 0] = 1.0
    with pytest.raises(ValueError, match="non-zero obs"):
        eb.validate_pair(compose, bad_v)

    # Reset True.
    bad_c = _clone(compose)
    bad_c["reset"][0, 0] = True
    with pytest.raises(ValueError, match="reset must be all False"):
        eb.validate_pair(bad_c, covered)


def test_invalid_arm_raises():
    with pytest.raises(ValueError, match="arm must be one of"):
        eb.training_batch("unknown", seed=DEV_SEED, n=DEV_N)


def test_duplicate_miss_in_shared_slot_is_rejected():
    compose, covered = _make_pair()
    for b in (compose, covered):
        b["obs"][0, :2, 73] = 1
    with pytest.raises(ValueError, match="missing-edge history"):
        eb.validate_pair(compose, covered)


def test_grid_and_shared_expert_labels():
    pair = _make_pair()
    with pytest.raises(ValueError, match="grid"):
        eb.validate_pair(*[{k: v[b["keys"][:, 4] != 3] for k, v in b.items()} for b in pair])
    for b in pair:
        b["actions"][0, 0] = 6
    with pytest.raises(ValueError, match="nonexpert"):
        eb.validate_pair(*pair)
