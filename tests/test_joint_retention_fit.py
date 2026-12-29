import numpy as np
from experiments.joint_retention_fit import traces


def test_joint_no_start_or_verify_alias():
    x = traces([11], False)
    assert x["x"].shape == (9 * 24, 12, 32)
    assert np.all(x["prev"][:, 0] == 6)
    mask = x["mask"][:, 1:]
    np.testing.assert_array_equal(x["prev"][:, 1:][mask], x["actions"][:, :-1][mask])
    assert np.any(x["prev"][:7 * 24] == 5)
    assert not np.any(x["prev"][-48:] == 5)
    assert np.all(np.sum((x["actions"][-48:] == 4), axis=1) == 1)
    probe = traces([11], True)
    assert not probe["mask"].any() and probe["predict_mask"].any()
    np.testing.assert_array_equal(probe["x"][:, 0], x["x"][:, 0])
