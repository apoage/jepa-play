import numpy as np

from experiments import inspect_run as runner


def test_public_threshold_beats_fixed_and_blind():
    batch = runner.world.build([11], (1, 2, 4))
    reference = runner.rollout(batch, threshold=True)
    fixed = runner.rollout(batch)
    assert reference[2].all() and not reference[3].any()
    assert fixed[3].any()
    for trace, count in [(reference, 1), (fixed, 0)]:
        scores = runner.inspect_score.score(batch, *trace)
        assert all(cell["groups"] == count for cell in scores.values())
    teacher = runner.world.expert(batch)
    assert np.array_equal(reference[0], np.where(teacher["mask"], teacher["actions"], -1))
