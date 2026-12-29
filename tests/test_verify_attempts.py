import numpy as np

from experiments import joint_retention_eval as joint


def test_rejected_check_does_not_disappear_when_no_secondary_read_occurs():
    actions = np.array([[1, 5, 0, 0, 0, 1, 5, 5],
                        [1, 5, 0, 0, 0, 1, 5, 2],
                        [5, -1, -1, -1, -1, -1, -1, -1],
                        [1, 5, 1, 5, 1, 5, -1, -1]])
    assert joint.invalid_attempts(actions).tolist() == [True, False, True, True]
