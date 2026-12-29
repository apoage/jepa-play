import numpy as np
import pytest
from experiments.dense_cues import observe


def test_last_two_are_distinct_from_depth():
    def run(config, get, ids, tap):
        for layer in range(config['num_hidden_layers'] + 1):
            if tap is not None:
                tap(layer, np.tile((ids + 10 * layer)[:, None], (1, 4)))
        return ids

    ids = np.array([4, 6, 8])
    config = dict(num_hidden_layers=2, hidden_size=4)
    logits, states = observe(run, config, None, ids, True)
    np.testing.assert_array_equal(states[:, :, 0], [[6, 8], [16, 18], [26, 28]])
    plain, no_states = observe(run, config, None, ids, False)
    assert no_states is None
    np.testing.assert_array_equal(logits, plain)


def test_missing_or_invalid_output():
    def skip(config, get, ids, tap):
        tap(1, ids)
    with pytest.raises(ValueError, match='out-of-order'):
        observe(skip, {}, None, np.arange(4), True)
    with pytest.raises(ValueError, match='logits'):
        observe(lambda *args, **kw: np.array([np.nan]), {}, None, np.arange(4), False)
