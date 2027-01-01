import numpy as np
import pytest

from experiments import a4g_oracle, a4g_routes
from experiments.a4b_data import policy_input
from jepa_play.a4b_caller import display


def test_tie_canonical_before_display_and_merge():
    a = np.full((8, 8), 90, dtype=np.uint8)
    b = np.full((8, 8), 90, dtype=np.uint8)
    # Two equal paths from hop 1; hop 3 joins at hub 2 and ties globally.
    a[1, 2] = a[1, 4] = a[3, 2] = 2
    b[2, :] = b[4, :] = 3
    paths = a4g_oracle.enumerate_paths(a, b, 7)[0]
    assert paths[:3] == [(6, 1, 2), (6, 1, 4), (6, 3, 2)]
    minimum, hop, hub = a4g_routes.routes(a, b, 7)
    assert (minimum[1, 0], hop[0], hub[0]) == (6, 1, 2)
    layout = np.array([1, 0, 3, 2, 1, 0, 4, 5, 6, 7], dtype=np.uint8)
    scores, truth = a4g_routes.translate(a, b, np.array([6, 7]), 0, layout)
    assert np.all(truth == 2)  # original hop 1 is displayed at slot 2
    assert scores.dtype == np.float32
    np.testing.assert_array_equal(display(scores[None])[0], truth)
    policy_input('open', scores=scores, online=True, trust=True, prices=(1, 2, 3))
    with pytest.raises(ValueError):
        policy_input('open', scores=scores, online=True, trust=True, prices=(1, 2, 3), truth=truth)


def test_world_excludes_other_repair_and_rolls_goals():
    a = np.full((8, 8), 50, dtype=np.uint8)
    b = np.full((8, 8), 50, dtype=np.uint8)
    a[2, 0] = a[5, 1] = 1
    b[0, 0] = b[1, 1] = 1
    layout = np.array([0, 1, *range(8)], dtype=np.uint8)
    _, truth = a4g_routes.translate(a, b, np.array([0, 1]), 7, layout)
    assert truth[0, 1] == 2
    assert truth[1, 2] == 5
    assert a4g_oracle.enumerate_paths(a, b, 1)[0][0] == (3, 2, 0)
    assert a4g_oracle.enumerate_paths(a, b, 0)[1][0] == (3, 5, 1)


def test_all_families_independent_enumeration_and_bytes():
    files = a4g_routes.generate()  # independently verifies every hop and path
    assert set(files) == {'graphs.npy', 'repairs.npy', 'layouts.npy',
                          'scores.npy', 'truth.npy', 'manifest.json'}
    assert files == a4g_routes.generate()
