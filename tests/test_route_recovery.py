import jax
import numpy as np
import pytest

from experiments import route_recovery as runner
from experiments import route_sensor as model


def test_motion_estimate_is_equivariant_to_sensor_and_storage_order():
    rng = np.random.default_rng(950)
    z = rng.normal(size=(4, 5, 32)).astype('f4')
    pair = np.tile([0, 3], (4, 1))
    old = model.project(z)
    evidence = old[:, [0, 2]]
    # The second sensor found the old occupant of a different, unobserved slot.
    expected = np.tile([False, False, True, True, False], (4, 1))
    np.testing.assert_array_equal(model.nearest(z, pair, evidence), expected)
    p = model.init(jax.random.PRNGKey(11))
    assert sum(v.size for v in p.values()) == 65
    raw = model.logits(p, z, pair, evidence)
    perm = np.array([4, 3, 0, 1, 2])
    result = model.logits(p, z[:, perm], np.argsort(perm)[pair[:, ::-1]], evidence[:, ::-1])
    np.testing.assert_allclose(result, raw[:, perm], atol=1e-6)


@pytest.mark.parametrize('which', [0, 1])
def test_redirect_target_and_flag_checks_are_distinct(which):
    tape = np.array([[2, 0, -1, -1, -1, -1, -1, -1]])
    other = np.array([1])  # The candidates outside the requested pair are 2,3,4.
    goal = np.arange(5)[None]
    goal[0, [which, 3]] = goal[0, [3, which]]
    flags = np.zeros((1, 8, 5), bool)
    metrics = runner.grade(tape, flags, goal, other, 2, which)
    assert metrics == dict(correct=1, wrong=0, timeout=0, flags=0)
    flags[0, 0, [which, 3]] = True
    assert runner.grade(tape, flags, goal, other, 2, which)['flags'] == 1
    assert runner.grade(tape, flags, goal, other, 2, 1-which)['wrong'] == 1
    flags[0, 1, 0] = True
    with pytest.raises(ValueError):
        runner.grade(tape, flags, goal, other, 2, which)


def test_passing_requires_each_control_and_the_original_clean_tape():
    records = {case: dict(learned=dict(correct=254, wrong=0, flags=254, different=0))
               for case in ('clean', 'miss', 'redirect')}
    for key in ('binary', 'initial', 'shuffled'):
        records['redirect'][key] = dict(correct=190)
    assert runner.passed(records, 256)
    records['redirect']['initial']['correct'] = 191
    assert not runner.passed(records, 256)
    records['redirect']['initial']['correct'] = 190
    records['clean']['learned']['different'] = 1
    assert not runner.passed(records, 256)
