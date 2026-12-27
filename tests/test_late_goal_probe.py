import numpy as np
from experiments import late_goal_data, late_goal_probe, late_goal_readout
from jepa_play import policy_step, recurrent, read_action


def test_replay_under_swapped_previews():
    params = read_action.upgrade(recurrent.init_params(11))
    w, b = policy_step._canonical_alignment_rows()
    params["w1"] = params["w1"].at[:64].set(w)
    params["b1"] = params["b1"].at[:64].set(b)
    policy_step.validate_alignment(params)
    x, y = late_goal_data.build(range(11, 14), 3)
    h = late_goal_probe.states(params, x)
    state = params["h0"]
    for obs in x[0, 0]:
        state = policy_step.step(params, obs, state).state
    np.testing.assert_allclose(h[0, 0], state, atol=1e-6)
    reset = late_goal_probe.states(params, x[:, :, -1:])
    np.testing.assert_array_equal(reset[:, 0], reset[:, 1])
    assert late_goal_readout.metrics(reset, y)["paired"] == 0
    assert late_goal_readout.metrics(x[:, :, 1, :32] - x[:, :, 2, :32], y)["paired"] == 3
