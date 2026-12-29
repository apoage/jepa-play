from experiments import report_eval as ev


def test_gate_requires_exact_prefix_and_control_margin():
    data = {}
    for arm in (*ev.RUNS, 'history', 'legacy', 'familiar', 'stress'):
        groups = 64 if arm in ('endpoint', 'direct', 'history', 'legacy', 'authored') else 44
        data[arm] = {'case': {gap: dict(won=list(range(groups)), ticks=100, tick_hits=100)
                              for gap in ev.legacy.GAP_KEYS}}
    assert all(r['passed'] for r in ev.summarize(data).values())
    assert not any(r['passed'] for r in ev.summarize(data, dev=True).values())
    data['endpoint']['case']['1']['prefix_errors'] = 1
    data['endpoint']['case']['2']['tick_hits'] = 99
    data['raw']['case']['4']['won'].append(44)
    assert not any(r['passed'] for r in ev.summarize(data).values())
