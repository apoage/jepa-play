"""Tests for experiments.tail_batch (J456-tail-batch)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import composed_score, tail_batch

DEV_SEED = 1402
DEV_N = 2
DEV_DELAYS = (1, 2)


def _mock_base(rows: int = 4) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(DEV_SEED)
    return {
        "obs": rng.standard_normal((rows, tail_batch.MAX_LEN, tail_batch.PACK_DIM)).astype(
            np.float32
        ),
        "actions": np.zeros((rows, tail_batch.MAX_LEN), dtype=np.int32),
        "valid": np.ones((rows, tail_batch.MAX_LEN), dtype=bool),
        "reset": np.zeros((rows, tail_batch.MAX_LEN), dtype=bool),
        "keys": np.zeros((rows, 7), dtype=np.int32),
    }


def test_invalid_curriculum_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown curriculum"):
        tail_batch.training_batch("other")


def test_mode_exclusion_and_keys() -> None:
    probe = tail_batch._build_appended_batch(
        "probe", seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS
    )
    stop = tail_batch._build_appended_batch(
        "stop", seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS
    )

    # n=2, delays=(1, 2), 2 sides, 2 allowed modes (shallow_hit, shallow_miss)
    expected_rows = DEV_N * len(DEV_DELAYS) * 2 * 2
    assert probe["obs"].shape == (expected_rows, tail_batch.MAX_LEN, tail_batch.PACK_DIM)
    assert stop["obs"].shape == (expected_rows, tail_batch.MAX_LEN, tail_batch.PACK_DIM)
    assert np.array_equal(probe["keys"], stop["keys"])

    # Only task=0, id=2000+i, mode_code in {20, 21} (shallow_hit/shallow_miss).
    assert np.all(probe["keys"][:, 0] == 0)
    assert np.all(probe["keys"][:, 1] >= 2000)
    assert set(probe["keys"][:, 4].tolist()) == {20, 21}
    assert np.all(probe["keys"][:, 5:] == 0)


def test_prefix_agreement_mismatch_divergence_and_padding() -> None:
    probe = tail_batch._build_appended_batch(
        "probe", seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS
    )
    stop = tail_batch._build_appended_batch(
        "stop", seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS
    )

    n_rows = probe["obs"].shape[0]
    for r in range(n_rows):
        d = int(probe["keys"][r, 2])
        s = int(probe["keys"][r, 3])
        is_miss = int(probe["keys"][r, 4]) == 21
        common = composed_score.expected_sequence(d, s, "clean")[:-1]
        k = len(common)

        # Identical observations and actions through the mismatch decision (t = k).
        assert np.array_equal(probe["obs"][r, : k + 1], stop["obs"][r, : k + 1])
        assert np.array_equal(probe["actions"][r, :k], stop["actions"][r, :k])
        assert probe["actions"][r, :k].tolist() == common

        # First target difference is at t = k (mismatch decision).
        assert probe["actions"][r, k] == composed_score.INSPECT_0
        assert stop["actions"][r, k] == composed_score.ABSTAIN

        # Terminal action and lengths.
        expected_probe_terminal = (
            composed_score.ABSTAIN if is_miss else composed_score.ANSWER
        )
        assert probe["actions"][r, k + 1] == expected_probe_terminal
        assert int(probe["valid"][r].sum()) == k + 2
        assert int(stop["valid"][r].sum()) == k + 1

        # Zero padding beyond valid and all-False resets.
        assert np.all(probe["obs"][r, k + 2 :] == 0.0)
        assert np.all(probe["actions"][r, k + 2 :] == 0)
        assert np.all(stop["obs"][r, k + 1 :] == 0.0)
        assert np.all(stop["actions"][r, k + 1 :] == 0)
        assert not np.any(probe["reset"][r])
        assert not np.any(stop["reset"][r])


def test_training_batch_uses_mocked_base_and_dev_generator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = _mock_base(rows=4)

    class _MockCombo:
        @staticmethod
        def training_batch(arm: str):
            assert arm == "mixed"
            return base

    monkeypatch.setattr(tail_batch, "_get_combination_batch", lambda: _MockCombo)
    monkeypatch.setattr(tail_batch, "DEFAULT_SEED", DEV_SEED)
    monkeypatch.setattr(tail_batch, "DEFAULT_N", DEV_N)
    monkeypatch.setattr(tail_batch, "DEFAULT_DELAYS", DEV_DELAYS)

    probe = tail_batch.training_batch("probe")
    stop = tail_batch.training_batch("stop")

    expected_appended = DEV_N * len(DEV_DELAYS) * 2 * 2
    expected_total = 4 + expected_appended
    for batch in (probe, stop):
        assert batch["obs"].shape == (expected_total, tail_batch.MAX_LEN, tail_batch.PACK_DIM)
        assert batch["actions"].shape == (expected_total, tail_batch.MAX_LEN)
        assert batch["valid"].shape == (expected_total, tail_batch.MAX_LEN)
        assert batch["reset"].shape == (expected_total, tail_batch.MAX_LEN)
        assert batch["keys"].shape == (expected_total, 7)
        assert np.array_equal(batch["obs"][:4], base["obs"])
        assert np.array_equal(batch["actions"][:4], base["actions"])
        assert np.array_equal(batch["valid"][:4], base["valid"])
        assert np.array_equal(batch["reset"][:4], base["reset"])
        assert np.array_equal(batch["keys"][:4], base["keys"])
