import jax
import numpy as np
import pytest

from experiments import bias_eval, memory_fit
from jepa_play import policy_step


def test_replay_resets_and_never_uses_reference_labels_as_inputs():
    params = memory_fit.init_memory_params(1402)
    obs = np.zeros((2, 78), np.float32)
    episodes = [(f, (0,), obs, np.full(2, i)) for i, f in enumerate(bias_eval.FAMILIES)]
    step = jax.jit(policy_step.step)
    x, y, index = bias_eval.record(params, episodes, step)
    assert np.array_equal(x, np.tile(x[:2], (4, 1)))
    assert not bias_eval.evaluate(x, y, index)["joint"]["strict"]["free"]["feasible"]
    with pytest.raises(ValueError):
        bias_eval.record(params, episodes * 2, step)
