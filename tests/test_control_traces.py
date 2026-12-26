"""Verification tests for J264-training-traces (experiments/control_traces.py)."""

from __future__ import annotations

import inspect

import numpy as np

from experiments.branch_clock import PACK_DIM
from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    INSPECT_0,
    INSPECT_1,
    MAX_OPS,
    NUM_ACTIONS,
    NUM_OUTCOMES,
    OUTCOME_RESTORED,
    RETURN,
    SAVE,
    VEC_DIM,
)
from experiments.control_traces import (
    NUM_EPISODES,
    PREDICT_ACTIONS,
    TrainingBatch,
    training_batch,
)

# Slice offsets inside pack(obs) (width 78)
LAST_ACTION_START = VEC_DIM + VEC_DIM  # 64
LAST_ACTION_END = LAST_ACTION_START + NUM_ACTIONS  # 70
LAST_OUTCOME_START = LAST_ACTION_END  # 70
LAST_OUTCOME_RESTORED_IDX = LAST_OUTCOME_START + OUTCOME_RESTORED  # 75
REMAINING_FRAC_IDX = LAST_OUTCOME_START + NUM_OUTCOMES  # 77


def test_signature_has_no_parameters():
    sig = inspect.signature(training_batch)
    assert len(sig.parameters) == 0


def test_shapes_dtypes_and_determinism():
    b1 = training_batch()
    b2 = training_batch()
    assert isinstance(b1, TrainingBatch)

    assert b1.observations.shape == (NUM_EPISODES, MAX_OPS, PACK_DIM) == (1536, 16, 78)
    assert b1.observations.dtype == np.float32
    assert b1.actions.shape == (1536, 16)
    assert b1.actions.dtype == np.int32
    assert b1.valid.shape == (1536, 16)
    assert b1.valid.dtype == bool
    assert b1.next_observations.shape == (1536, 16, 78)
    assert b1.next_observations.dtype == np.float32
    assert b1.predict.shape == (1536, 16)
    assert b1.predict.dtype == bool
    assert b1.groups.shape == (1536,)
    assert b1.groups.dtype == np.int32

    assert np.array_equal(b1.observations, b2.observations)
    assert np.array_equal(b1.actions, b2.actions)
    assert np.array_equal(b1.valid, b2.valid)
    assert np.array_equal(b1.next_observations, b2.next_observations)
    assert np.array_equal(b1.predict, b2.predict)
    assert np.array_equal(b1.groups, b2.groups)


def test_masks_padding_terminal_and_successor_consistency():
    batch = training_batch()

    # Padding must be completely zeroed.
    assert np.all(batch.observations[~batch.valid] == 0.0)
    assert np.all(batch.actions[~batch.valid] == 0)
    assert np.all(batch.next_observations[~batch.valid] == 0.0)
    assert not np.any(batch.predict[~batch.valid])

    # Unused next_observations (~predict) must be zeroed.
    assert np.all(batch.next_observations[~batch.predict] == 0.0)

    # All six actions must be represented on valid steps.
    unique_actions = set(np.unique(batch.actions[batch.valid]).tolist())
    assert unique_actions == {SAVE, INSPECT_0, INSPECT_1, RETURN, ANSWER, ABSTAIN}

    for i in range(NUM_EPISODES):
        valid_steps = np.flatnonzero(batch.valid[i])
        n_steps = len(valid_steps)
        assert 1 <= n_steps <= MAX_OPS
        # Valid steps must form a contiguous prefix [0..n_steps-1].
        assert np.array_equal(valid_steps, np.arange(n_steps))

        # Final valid step must be ANSWER or ABSTAIN and must not have predict=True.
        last_t = n_steps - 1
        last_act = int(batch.actions[i, last_t])
        assert last_act in (ANSWER, ABSTAIN)
        assert not batch.predict[i, last_t]

        for t in range(n_steps):
            act = int(batch.actions[i, t])
            if act in PREDICT_ACTIONS and t < last_t:
                assert batch.predict[i, t]
                assert np.array_equal(
                    batch.next_observations[i, t],
                    batch.observations[i, t + 1],
                )
            else:
                assert not batch.predict[i, t]
                assert np.all(batch.next_observations[i, t] == 0.0)


def test_no_leakage_in_packed_inputs():
    batch = training_batch()
    obs = batch.observations

    # No current/last action, no time/remaining_frac, no restored-vs-saved bit.
    assert np.all(obs[:, :, LAST_ACTION_START:LAST_ACTION_END] == 0.0)
    assert np.all(obs[:, :, LAST_OUTCOME_RESTORED_IDX] == 0.0)
    assert np.all(obs[:, :, REMAINING_FRAC_IDX] == 0.0)
    assert np.all(np.isfinite(obs))
    assert np.all(np.isfinite(batch.next_observations))


def test_group_structure_complete_missing_prefix_and_mirror_root_symmetry():
    batch = training_batch()

    # Each group has 4 episodes: [orig_complete, orig_missing, mirror_complete, mirror_missing].
    assert len(np.unique(batch.groups)) == NUM_EPISODES // 4
    for g_start in range(0, NUM_EPISODES, 4):
        assert np.all(batch.groups[g_start : g_start + 4] == batch.groups[g_start])

        oc, om, mc, mm = g_start, g_start + 1, g_start + 2, g_start + 3

        # Mirrored root initial observation equality.
        assert np.array_equal(batch.observations[oc, 0], batch.observations[mc, 0])
        assert np.array_equal(batch.observations[om, 0], batch.observations[mm, 0])

        # Complete vs missing prefix equality prior to the changed edge.
        for c_idx, m_idx in ((oc, om), (mc, mm)):
            n_c = int(batch.valid[c_idx].sum())
            n_m = int(batch.valid[m_idx].sum())
            # Must agree at root and at least through the first action.
            min_len = min(n_c, n_m)
            assert min_len >= 2
            assert np.array_equal(batch.observations[c_idx, 0], batch.observations[m_idx, 0])
            assert batch.actions[c_idx, 0] == batch.actions[m_idx, 0]
            # The first differing observation occurs before or at termination.
            diffs = [
                t
                for t in range(min_len)
                if not np.array_equal(batch.observations[c_idx, t], batch.observations[m_idx, t])
            ]
            assert len(diffs) >= 1
            first_diff = diffs[0]
            # Before first_diff, actions must match (strictly causal).
            assert np.array_equal(
                batch.actions[c_idx, :first_diff],
                batch.actions[m_idx, :first_diff],
            )


def test_demonstrations_require_history_and_are_causally_consistent():
    batch = training_batch()
    current_actions = {}
    prefix_action = {}
    for i, mask in enumerate(batch.valid):
        history = []
        for t in np.flatnonzero(mask):
            obs = batch.observations[i, t].tobytes()
            action = int(batch.actions[i, t])
            current_actions.setdefault(obs, set()).add(action)
            history.append(obs)
            assert prefix_action.setdefault(tuple(history), action) == action
    assert len(current_actions) == 2944
    assert sum(len(actions) > 1 for actions in current_actions.values()) == 1152
    assert len(prefix_action) == 5888
