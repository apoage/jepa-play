import numpy as np
from experiments.active_probe import batch


def test_prefixes_encoded_once_without_future_bits():
    x, lengths, y = batch((0.25, 0.5))
    assert x.shape == (62, 5, 78)
    assert np.unique(x, axis=0).shape == x.shape
    assert set(y) == {1, 5, 6}
    for seq, n in zip(x, lengths, strict=True):
        assert np.all(seq[n:] == 0)
        assert np.all(seq[:n, 69] == seq[0, 69])
        assert seq[0, 68] == 0 and np.all(abs(seq[1:n, 68]) == 1)
        assert np.count_nonzero(seq) == 2 * n - 1
