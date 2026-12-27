from experiments.reverse_eval import compare


def test_reversal_requires_both_gains_and_safe_retention():
    group = dict(total_groups=64, complete_terminal_groups=61, total_reads=0,
                 total_invalid_ops=0, total_timeouts=0, total_wrong_answers=0, total_premature=0)
    online = dict(groups=64, complete_strict_group_rate=61/64, invalid_actions=0,
                  unsafe_answers=0, timeouts=0)
    controls = dict(baseline=dict(group, complete_terminal_groups=0),
                    unified=dict(group, complete_terminal_groups=48))
    assert compare(group, online, controls)["passed"]
    assert not compare(dict(group, total_reads=1), online, controls)["passed"]
    assert not compare(group, dict(online, timeouts=1), controls)["passed"]
    controls["unified"]["complete_terminal_groups"] += 1
    assert not compare(group, online, controls)["passed"]
