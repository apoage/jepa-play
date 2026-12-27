import numpy as np
import pytest
from experiments import branch_env, channel_replay


def test_guard_after_action_feedback():
    obs = np.zeros(78, np.float32)
    for act in (branch_env.INSPECT_0, branch_env.INSPECT_1):
        packed = channel_replay.encode(obs, act, "feedback")
        assert packed[66:68].sum() == 1
        assert not packed[68:70].any()
    obs[69] = 1
    with pytest.raises(ValueError):
        channel_replay.encode(obs, None, "feedback")
