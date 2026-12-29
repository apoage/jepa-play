import numpy as np
from experiments import report_eval, report_raw_eval


def test_raw_gate_must_retain_scalar_and_beat_random():
    data = {}
    controls = ('shuffled', 'random', 'reset', 'swap')
    for arm in (*report_eval.RUNS, 'random', 'scalar', 'history', 'legacy', 'familiar', 'stress'):
        groups = 40 if arm in controls else 64
        data[arm] = {'case': {gap: dict(won=list(range(groups)), ticks=100, tick_hits=100)
                              for gap in report_eval.legacy.GAP_KEYS}}
    data['endpoint']['case']['1']['won'] = list(range(62))
    data['endpoint']['case']['2']['won'] = list(range(61))
    data['random']['case']['4']['won'] = list(range(45))
    r = report_eval.summarize(data, raw_inputs=True)
    assert r['1']['passed'] and r['1']['scalar_joint'] == 64
    assert not r['2']['passed'] and not r['4']['passed']


def test_bridge_replaces_supplied_scores(tmp_path):
    for arm in ('endpoint', 'direct', 'shuffled'):
        np.savez(tmp_path / f'bilinear-{arm}-11.npz', W=np.eye(31, dtype=np.float32), b=np.float32(-.5))
    run = report_raw_eval.reader(tmp_path, 11, 'bilinear')
    batch = dict(mode='clean', cue=np.eye(1, 31, dtype=np.float32), seed=np.array([19]))
    for arm in ('endpoint', 'swap', 'erase'):
        gate, obs = run(batch, 1, (-1, -1), 'ABBA', arm)
        np.testing.assert_array_equal(obs[..., -1], [[1, -1, -1, 1]])
        assert not np.any(obs[..., 1:-1])
        np.testing.assert_array_equal(obs[0, :, 0] > 0, [arm == 'endpoint', arm == 'swap',
                                                        arm == 'swap', arm == 'endpoint'])
