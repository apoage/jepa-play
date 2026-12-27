"""Tiny CPU unit tests for experiments.combination_batch (J443)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import branch_env, combination_batch, composed_world, feedback_batch, memory_world


def _mock_base_batch() -> dict[str, np.ndarray]:
    obs = np.zeros((2, 12, 78), dtype=np.float32)
    actions = np.zeros((2, 12), dtype=np.int32)
    valid = np.zeros((2, 12), dtype=bool)
    reset = np.zeros((2, 12), dtype=bool)
    keys = np.array(
        [
            [0, 0, 1, 0, 0, 0, 0],  # task 0 revision
            [1, 0, 1, 0, 0, 0, 0],  # task 1 memory
        ],
        dtype=np.int32,
    )
    # Row 0 (revision): INSPECT_0, INSPECT_1, ANSWER
    actions[0, :3] = [branch_env.INSPECT_0, branch_env.INSPECT_1, branch_env.ANSWER]
    valid[0, :3] = True
    # Row 1 (memory): SAVE, ANSWER
    actions[1, :2] = [branch_env.SAVE, branch_env.ANSWER]
    valid[1, :2] = True
    return {"obs": obs, "actions": actions, "valid": valid, "reset": reset, "keys": keys}


def test_validate_arm_rejects_unknown():
    with pytest.raises(ValueError):
        combination_batch.training_batch("conflict")


@pytest.mark.parametrize("arm", ("mixed", "separate"))
def test_build_appended_batch_tiny_dev_world(arm: str):
    batch = combination_batch._build_appended_batch(arm=arm, seed=1402, n=2, delays=(1,))
    # n=2, delays=(1,), s in (0,1) -> 4 triples * 4 modes = 16 rows
    assert batch["obs"].shape == (16, 12, 78)
    assert batch["actions"].shape == (16, 12)
    assert batch["valid"].shape == (16, 12)
    assert batch["reset"].shape == (16, 12)
    assert batch["keys"].shape == (16, 7)

    # All appended rows have task == 0, reset all False
    assert np.all(batch["keys"][:, 0] == 0)
    assert not np.any(batch["reset"])

    conflict_idx = composed_world.MODES.index("conflict")
    assert np.all(batch["keys"][:, 4] != 10 + conflict_idx)

    mode_codes = set(int(x) - 10 for x in batch["keys"][:, 4])
    expected_modes = (
        {"online_direct", "online_switch", "clean", "absent"}
        if arm == "mixed"
        else {"online_direct", "online_switch", "offline_direct", "offline_gap"}
    )
    expected_codes = {composed_world.MODES.index(m) for m in expected_modes}
    assert mode_codes == expected_codes

    # Verify key offset 1000 + i
    assert set(int(x) for x in batch["keys"][:, 1]) == {1000, 1001}

    # Verify zero padding and no feedback leakage
    for r in range(batch["obs"].shape[0]):
        for t in range(12):
            if not batch["valid"][r, t]:
                assert np.all(batch["obs"][r, t] == 0.0)
                assert batch["actions"][r, t] == 0
                continue
            s66 = batch["obs"][r, t, feedback_batch.FEEDBACK_SLOT_0]
            s67 = batch["obs"][r, t, feedback_batch.FEEDBACK_SLOT_1]
            if t == 0:
                assert s66 == 0.0 and s67 == 0.0
            else:
                prev = int(batch["actions"][r, t - 1])
                assert s66 == (1.0 if prev == branch_env.INSPECT_0 else 0.0)
                assert s67 == (1.0 if prev == branch_env.INSPECT_1 else 0.0)


def test_training_batch_uniform_feedback_and_base_order(monkeypatch):
    base = _mock_base_batch()
    captured_arms: list[str] = []

    def fake_feedback_batch(arm: str):
        captured_arms.append(arm)
        return {k: v.copy() for k, v in base.items()}

    monkeypatch.setattr(feedback_batch, "training_batch", fake_feedback_batch)
    monkeypatch.setattr(combination_batch, "DEFAULT_SEED", 1403)
    monkeypatch.setattr(combination_batch, "DEFAULT_N", 1)
    monkeypatch.setattr(combination_batch, "DEFAULT_DELAYS", (1,))

    out = combination_batch.training_batch("mixed")
    assert captured_arms == ["feedback"]
    # 2 base rows + 1*1*2*4 = 8 appended rows
    assert out["obs"].shape == (10, 12, 78)
    assert np.array_equal(out["keys"][:2], base["keys"])
    assert np.array_equal(out["actions"][:2], base["actions"])
    assert np.array_equal(out["valid"][:2], base["valid"])

    # Task 0 revision row received uniform feedback encoding
    assert out["obs"][0, 0, feedback_batch.FEEDBACK_SLOT_0] == 0.0
    assert out["obs"][0, 0, feedback_batch.FEEDBACK_SLOT_1] == 0.0
    assert out["obs"][0, 1, feedback_batch.FEEDBACK_SLOT_0] == 1.0
    assert out["obs"][0, 1, feedback_batch.FEEDBACK_SLOT_1] == 0.0
    assert out["obs"][0, 2, feedback_batch.FEEDBACK_SLOT_0] == 0.0
    assert out["obs"][0, 2, feedback_batch.FEEDBACK_SLOT_1] == 1.0
    assert out["obs"][0, 3, feedback_batch.FEEDBACK_SLOT_0] == 0.0
    assert out["obs"][0, 3, feedback_batch.FEEDBACK_SLOT_1] == 0.0


def test_rollout_expert_aborts_on_invalid_early_or_nonterminal():
    class _FakeEnv:
        def __init__(self, steps):
            self._steps = list(steps)
            self._i = 0
            self.invalid = 0

        def reset(self):
            return np.zeros((78,), dtype=np.float32)

        def step(self, action):
            outcome, done, inv = self._steps[self._i]
            self._i += 1
            self.invalid += inv
            return np.zeros((78,), dtype=np.float32), outcome, done

    class _FakeMW:
        OUTCOME_INVALID = memory_world.OUTCOME_INVALID

        def __init__(self, steps):
            self._steps = steps

        def MemoryEnv(self, world):
            return _FakeEnv(self._steps)

    class _FakeCW:
        @staticmethod
        def expert_actions(d, s, mode):
            return (branch_env.INSPECT_0, branch_env.ANSWER)

    # Invalid step
    with pytest.raises(RuntimeError, match="Invalid"):
        combination_batch._rollout_expert(
            None, 1, 0, "online_direct", feedback_batch, _FakeCW,
            _FakeMW([(memory_world.OUTCOME_INVALID, False, 1), (0, True, 0)]),
        )

    # Early termination
    with pytest.raises(RuntimeError, match="Early termination"):
        combination_batch._rollout_expert(
            None, 1, 0, "online_direct", feedback_batch, _FakeCW,
            _FakeMW([(0, True, 0), (0, True, 0)]),
        )

    # Nonterminal rollout
    with pytest.raises(RuntimeError, match="Nonterminal"):
        combination_batch._rollout_expert(
            None, 1, 0, "online_direct", feedback_batch, _FakeCW,
            _FakeMW([(0, False, 0), (0, False, 0)]),
        )


def test_common_demonstrations_share_shuffle_positions():
    separate, mixed = [
        combination_batch._build_appended_batch(arm, seed=1403, n=2, delays=(1, 2))
        for arm in ("separate", "mixed")
    ]
    for batch, codes in [(separate, [11, 13, 10, 14]), (mixed, [11, 13, 15, 16])]:
        expected = [[1000 + i, d, s, code] for i in range(2) for d in (1, 2)
                    for s in (0, 1) for code in codes]
        np.testing.assert_array_equal(batch["keys"][:, 1:5], expected)
    for field in separate:
        for index in (0, 1):
            np.testing.assert_array_equal(separate[field][index::4], mixed[field][index::4])
