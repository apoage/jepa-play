from experiments.visibility_score import same_actions


def test_trace_comparison_is_paired_and_order_independent():
    first = dict(policy="p", seed=11, delay=1, order=0, goal=0, mode="clean", actions=[1, 4])
    second = dict(first, order=1, actions=[2, 4])
    normal = [first, second]
    assert same_actions(normal, [second, first])
    assert not same_actions(normal, [first, dict(second, actions=[1, 4])])
    assert not same_actions(normal, [first, dict(second, mode="absent")])
