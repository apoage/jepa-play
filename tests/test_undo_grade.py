import numpy as np
import pytest

from experiments.undo_grade import replay


def test_replay_does_not_change_physics_on_rollbacks():
    tape = np.array([[2, 6, 6, 0], [2, 0, -1, -1], [2, 6, 6, 2]])
    goal = np.array([[1, 2, 0], [1, 0, 2], [2, 1, 0]])
    flags = np.zeros_like(tape, bool)
    first = replay(tape, flags, goal, 2)
    flags[0, 1] = flags[1, 0] = True
    second = replay(tape, flags, goal, 2)
    assert second['correct'].tolist() == first['correct'].tolist() == [True, True, False]
    assert second['exact'].tolist() == [True, False, False]
    assert second['attempted'].tolist() == [True, False, True]
    assert second['false_rollbacks'].tolist() == [0, 1, 0]


@pytest.mark.parametrize('bad', [[0, 2, -1], [-1, -1, -1], [3, 0, -1], [5, 0, -1]])
def test_reject_malformed_rows(bad):
    with pytest.raises(ValueError):
        replay(np.array([bad]), np.zeros((1, 3), bool), np.array([[1, 0]]), 0)
