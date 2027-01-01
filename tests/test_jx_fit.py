"""JXF train-only fixtures. No real fit, world files or admission."""

import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import jx_fit
from experiments.a3_parity import synthetic_panel
from jepa_play import a3_models, a4b_policy, jx_model, readiness


def test_frozen_protocol_and_drift(tmp_path):
    assert len(jx_fit.check_frozen_protocol()) == 64
    path = tmp_path / 'protocol.md'
    path.write_text('changed')
    with pytest.raises(ValueError, match='drift'):
        jx_fit.check_frozen_protocol(path)


def test_schedule_pairing_and_determinism():
    assert jx_fit.jx_model.PAIRS == dict(zip(range(31, 36), range(41, 46)))
    first = jx_fit.policy_schedule(41, 17, steps=3, batch=4)
    second = jx_fit.policy_schedule(41, 17, steps=3, batch=4)
    rng = np.random.Generator(np.random.PCG64(1714041))
    for actual, expected, bound in zip(first, second, (17, 2, 5, 3), strict=True):
        assert np.array_equal(actual, expected)
        assert np.array_equal(actual, rng.integers(bound, size=(3, 4), dtype=np.int64))
    assert jx_fit.schedule_digest(first) == jx_fit.schedule_digest(second)
    assert jx_fit.schedule_digest(first) != jx_fit.schedule_digest(
        jx_fit.policy_schedule(42, 17, steps=3, batch=4))
    with pytest.raises(ValueError):
        jx_fit.policy_schedule(31)


def test_isolation_rejects_planted_gradient_and_nan():
    predictor = {'x': jnp.array([1., 2.])}
    jx_fit.require_isolated(lambda p: jax.lax.stop_gradient(p['x']).sum(), predictor)
    with pytest.raises(ValueError, match='gradient reaches'):
        jx_fit.require_isolated(lambda p: p['x'].sum(), predictor)
    with pytest.raises(ValueError, match='nonfinite'):
        jx_fit.require_isolated(lambda p: p['x'].sum() * jnp.nan, predictor)


def test_service_modes_and_bills():
    service = np.arange(6).reshape(1, 2, 3)
    zeros = np.zeros(5, np.int64)
    batch, costs = jx_fit.intervention(np.zeros(1), service,
        (zeros, zeros, np.arange(5), np.array([0, 1, 2, 1, 2])))
    assert batch[1].tolist() == [True, True, False, True, True]
    assert batch[2].tolist() == [True, True, True, False, False]
    assert batch[-1].tolist() == [0, -1, -1, 1, 5]
    assert costs == dict(calls=4, reads=3, credits=8, prices=[1, 1, 2, 1], offline_reads=0)
    with pytest.raises(ValueError, match='nonfinite'):
        jx_fit.log_step([], 1, (1., np.nan, 0., True))


def test_planted_fit(tmp_path, monkeypatch):
    monkeypatch.setattr(jx_fit, 'ORIGIN', time.monotonic() - 900)
    steps = 32
    panel = synthetic_panel()
    state, pred_log, info = jx_fit.fit_predictor(panel, 31, 'J', steps)
    predictor = dict(online=state.online, ema=state.ema)
    colors = np.broadcast_to(np.arange(4, dtype=np.int32).reshape(2, 2, 1, 1), (2, 2, 8, 1))
    rows = [dict(key=['register', 1, i, g, h, s], stratum='fixture') for i in range(2)
            for g in range(8) for h in range(2) for s in range(2)]
    service = np.zeros((len(rows), 2, 3), np.int32)
    table, service, contrast = jx_fit.displays(predictor, {1: (colors, rows, service)}, 'J')
    assert contrast['fixture']['different'] > 0
    draws = jx_fit.policy_schedule(41, len(table), steps=steps)
    initial = a4b_policy.initialize(41)
    dry = jx_fit.dry_policy(initial, table, service, draws)
    assert dry['cpu'] > 0
    params, opt, log, stats = jx_fit.fit_policy(initial, table, service, draws, 0, window=4)
    assert 900 <= info['first_100']['cpu'] <= info['total']['cpu'] <= stats['first_100']['cpu']
    assert stats['incremental_100'] < stats['first_100']['cpu'] - 900
    poisoned = (initial[0].at[0, 0].set(jnp.nan), *initial[1:])
    with pytest.raises(ValueError, match='nonfinite update'):
        jx_fit.fit_policy(poisoned, table, service, draws, 0, window=4)
    assert stats['first_mean'] == np.mean(np.asarray(log)[:4, 1])
    np.testing.assert_allclose(np.asarray(log)[:, 1], np.sum(np.array(stats['terms'], np.float32), 1))
    assert len(log) == len(pred_log) == steps
    frozen = dict(worlds='a'*64, sources={'experiments/jx_fit.py': jx_fit.digest(jx_fit.Path(jx_fit.__file__))},
                  config=dict(updates=[[steps, 64], [steps, 128]]))
    path = tmp_path / '31-41-J+P'
    receipt = jx_fit.save_final(path, frozen, 31, 'J+P', state, params, opt, draws,
        dict(predictor=pred_log, policy=log), dict(predictor=info, policy=stats, dry=dry,
                                                  predictor_sha256=jx_fit.leaf_hash(predictor)))
    seal = readiness.identity(receipt)
    assert receipt == readiness.read(path / 'candidate.json') and receipt['verdict'] == 'pending'
    restored, opts = jx_fit.restore(path, frozen, receipt, seal)
    for a, b in zip(jax.tree.leaves(opts), jax.tree.leaves((state.opt, opt)), strict=True):
        np.testing.assert_array_equal(a, b)
    assert jx_fit.leaf_hash(restored['predictor']) == jx_fit.leaf_hash(predictor)
    print(path, seal, receipt['checkpoint_sha256'], info['total'], stats['total'])
    with pytest.raises(ValueError):
        jx_fit.restore(path, frozen, dict(receipt, policy_seed=42), seal)
    checkpoint = path / 'final.jxm'
    original = checkpoint.read_bytes()
    checkpoint.write_bytes(original + b'!')
    with pytest.raises(ValueError, match='digest'):
        jx_fit.restore(path, frozen, receipt, seal)
    checkpoint.write_bytes(original)


def test_actual_detached_loss_and_stopped_ema():
    tree = jx_model.initialize(31)
    starts = jnp.tile(jnp.arange(8), (2, 1))
    colors = jnp.zeros((2, 8, 1), jnp.int32)

    def loss(p):
        scores = jx_model.predict(p, starts, colors, jnp.arange(4), arm='J').display
        return a4b_policy.objective(tree['policy'], scores[None], jnp.ones(1, bool), jnp.ones(1, bool),
                                    jnp.zeros(1, int), jnp.zeros(1, int), 0)[0]

    jx_fit.require_isolated(loss, tree['predictor'])
    batch = synthetic_panel()[1]
    jx_fit.require_isolated(lambda ema: a3_models.loss(tree['predictor']['online'], ema, batch, 'J'),
                            tree['predictor']['ema'])


def test_process_origin_and_no_second_seed(tmp_path, monkeypatch):
    origin = time.monotonic() - 10
    monkeypatch.setenv('JX_PROCESS_START', str(origin))
    trainer = runpy.run_path(jx_fit.__file__)
    assert trainer['ORIGIN'] == origin and trainer['elapsed']()['wall'] >= 10
    monkeypatch.setattr(jx_model, 'initialize', lambda seed: None)
    with pytest.raises(ValueError, match='history count'):
        trainer['fit_seed'](tmp_path, {}, {}, {}, 31, 'fixture')
    with pytest.raises(ValueError, match='second fit_seed'):
        trainer['fit_seed'](tmp_path, {}, {}, {}, 32, 'fixture')


def test_first_gate_includes_shared_and_lock(tmp_path):
    jx_fit.write(tmp_path / 'lock-cost.json', dict(origin=1, exit=3, wall=2, cpu=2, cores=1))
    base = tmp_path / '31'
    base.mkdir()
    with pytest.raises(ValueError, match='CPU cap'):
        jx_fit.first_gate(base, dict(cpu=1000, wall=1000), 900)
    gate = readiness.read(base / 'first100.json')
    assert gate['projected_matrix_cpu'] == 2 + 5 * (900 + 4 * 1600 + 7 * 2048)
    assert gate['projected_matrix_cpu'] > gate['jx_cap'] == 22 * 3600
    assert gate['fit_cap'] == 6 * 3600


@pytest.mark.parametrize('over', ['pilot', 'seal', None])
def test_launcher_pilot_and_exit(tmp_path, over):
    # Real lane supervisor, inert trainer, all logical CPU IDs mapped to one allowed CPU.
    repo = Path(__file__).resolve().parents[1]
    pin = tmp_path / 'taskset'
    pin.write_text(f'#!/bin/sh\nshift 2\nexec /usr/bin/taskset -c {min(os.sched_getaffinity(0))} "$@"\n')
    pin.chmod(0o755)
    fixture = tmp_path / 'experiments'
    fixture.mkdir()
    (fixture / '__init__.py').touch()
    (fixture / 'jx_fit.py').write_text('''
import atexit, os, sys, time
from pathlib import Path
from tools.jx_lane import check_budget
assert float(os.environ['JX_PROCESS_START']) < time.monotonic()
action, root = sys.argv[1], Path(sys.argv[2])
if action == 'lock':
    print('fixture')
elif action == 'fit':
    base = root / sys.argv[sys.argv.index('--seed') + 1]
    base.mkdir()
    (base / 'first100.json').write_text('{}')
    check_budget(int(os.environ['PROJECTION']))
    atexit.register(time.sleep, .02)
else:
    (root / 'pre-seal.json').write_text(os.environ['PRIOR'])
    (root / 'pending-cohort.json').write_text('{}')
    atexit.register(time.sleep, .02)
''')

    def launch(action):
        env = dict(os.environ, PYTHON=sys.executable, PYTHONPATH=str(repo),
                   PATH=f"{tmp_path}:{os.environ['PATH']}", PROJECTION='90000' if over == 'pilot' else '1',
                   PRIOR='{"cpu": 21600}' if over == 'seal' else '{"cpu": 42}')
        return subprocess.run(['bash', repo / 'tools/jx_fits.sh', action, 'fixture', '0', '1', '2', '3'],
                              cwd=tmp_path, env=env, text=True, capture_output=True)

    result = launch('train')
    root = tmp_path / '.data/jx-fits'
    if over == 'pilot':
        assert result.returncode and 'matrix=90000' in result.stderr
        assert sorted(root.glob('*.log')) == [root / '31.log']
        return
    assert result.returncode == 0, result.stderr
    for seed in jx_model.PAIRS:
        assert jx_fit.charge(root / str(seed) / 'complete.json') >= .02
    result = launch('seal')
    if over == 'seal':
        assert result.returncode and 'CPU cap' in result.stderr
        assert not (root / 'cohort.json').exists()
        return
    assert result.returncode == 0, result.stderr
    assert readiness.read(root / 'seal-cost.json')['total_cpu'] >= 42.02
    assert (root / 'cohort.json').exists()
