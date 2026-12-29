import numpy as np

from experiments import exchange_fit, exchange_walk, exchange_world


def test_replay_walks_with_no_filtering():
    x, desired, tape = exchange_walk.walks()
    np.testing.assert_array_equal(x, exchange_fit.observations(880000, 512, 4)[0])
    np.testing.assert_array_equal((tape > 0).sum(axis=1), np.arange(512) // 128)
    actual = np.tile(np.arange(4), (512, 1))
    for commands in tape.T:
        actual = exchange_world.execute(actual, np.maximum(commands, 0))
    np.testing.assert_array_equal(desired, x[np.arange(512)[:, None], actual])
    canceled = (x == desired).all(axis=(1, 2)) & (tape[:, 0] > 0)
    assert canceled.any()
    _, _, targets = exchange_walk.examples(False)
    assert targets[canceled, 0].sum() == 0
    np.testing.assert_array_equal(tape[:, 0], np.argmax(targets, axis=1))
    assert np.all(targets.sum(axis=1) == 1)


def test_control_permutation_only(monkeypatch):
    def forbidden(*args):
        raise AssertionError("oracle must stay out of walk generation")
    for name in ("distance", "execute", "labels", "worlds"):
        monkeypatch.setattr(exchange_world, name, forbidden)
    x, y, labels = exchange_walk.examples(False)
    x2, y2, shuffled = exchange_walk.examples(True)
    np.testing.assert_array_equal(x, x2)
    np.testing.assert_array_equal(y, y2)
    np.testing.assert_array_equal(labels.sum(axis=0), shuffled.sum(axis=0))
    assert not np.array_equal(labels, shuffled)
