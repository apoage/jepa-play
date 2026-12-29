import jax
import numpy as np
import pytest

from experiments import missing_run as run


@pytest.mark.parametrize("mode", run.MODES)
def test_reference_traces_and_interventions(mode):
    batch = run.world.build([11], (1, 2, 4), mode)
    teacher = run.world.expert(batch)
    trace = run.rollout(batch)
    assert np.array_equal(trace[0], np.where(teacher["mask"], teacher["actions"], -1))
    scores = run.scoring.score(batch, *trace)
    assert all(list(v["won"]) == [11] for v in scores.values())
    probes = run.world.expert(batch, intervention=True)
    for i, commands in enumerate(probes["actions"]):
        start = batch["lead"][i]
        second = start + batch["gap"][i] + 1
        expected = [p for p in range(10) if p not in (start, second)][:2]
        positions = [int(np.sum(commands[:t] == 0)) for t in np.flatnonzero(commands == 1)]
        assert positions == expected


def test_new_action_variant_preserves_original_dimensions():
    key = jax.random.PRNGKey(0)
    for num in (4, 5):
        p = run.model.init_params(key, num_actions=num)
        assert p["prev_emb"].shape == (num + 1, 32)
        assert p["policy_b"].shape == (num,)
        assert p["aux_cmd_emb"].shape == (num, 38)
