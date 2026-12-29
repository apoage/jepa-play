import numpy as np

from experiments.exchange_word_eval import eligible, nearest


def test_nearest_target_slot_order_and_ambiguous():
    bank = np.repeat(np.eye(32)[:, None], 2, axis=1)
    ids = np.array([[10, 5, 19], [6, 9, 0]])
    goal = np.array([[2, 0, 1], [1, 0, 2]])
    np.testing.assert_array_equal(nearest(bank, ids, goal), goal)
    bank[10, 1] = bank[5, 0] + bank[10, 0]
    np.testing.assert_array_equal(nearest(bank, ids, goal)[0], [2, -1, 1])


def test_eligibility_checks_safety_and_all_controls():
    base = dict(shortest=100, timeout=0, wrong_stop=0, multi=40, multi_shortest=40)
    control = dict(multi_shortest=30)
    cell = dict(exact=base, alias=base, shifted=control, random=control, freeze=control)
    assert eligible(cell, 100)
    for k in ('alias', 'exact'):
        for metric in ('timeout', 'wrong_stop'):
            assert not eligible({**cell, k: {**base, metric: 1}}, 100)
    for k in ('shifted', 'random', 'freeze'):
        assert not eligible({**cell, k: dict(multi_shortest=31)}, 100)
