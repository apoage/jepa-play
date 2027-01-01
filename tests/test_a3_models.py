"""Synthetic train fixtures only. No graph/register panel or held queries."""

import hashlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.a3_parity import size, synthetic_panel
from jepa_play import a3_models as m


def test_shapes_and_clean_rollout():
    s = m.init(31)
    assert size(s.ema) == 1344 and size(s.online) == 13632
    assert s.online['bank'].shape == (12, 32, 32)
    for name, value in s.ema.items():
        np.testing.assert_array_equal(value, s.online['encoder'][name])
        if name.startswith('b'):
            assert not value.any()
    assert all(v.dtype == jnp.float32 for v in jax.tree.leaves(s.online))
    batch = synthetic_panel()[3]
    pred = m.predict_batch(s.online, batch)
    assert pred.shape == (96, 2, 3, 32)
    np.testing.assert_allclose(np.linalg.norm(pred, axis=-1), 1, atol=2e-6)
    changed = batch._replace(successors=(batch.successors + 2) % 8)
    np.testing.assert_array_equal(m.predict_batch(s.online, changed), pred)
    np.testing.assert_array_equal(m.goal_book(s.online, s.ema, 'R'), np.eye(8, 32))
    # Register-shaped input, no program execution or new parameters.
    starts = np.eye(8, dtype=np.float32)
    actions = np.tile(np.arange(8), (8, 1))
    z = m.rollout(s.online, starts, actions)
    assert z.shape == (8, 8, 32)
    np.testing.assert_array_equal(z[::-1], m.rollout(s.online, starts[::-1], actions))


@pytest.mark.parametrize('arm', m.ARMS)
def test_gradients_and_post_adam_ema(arm):
    s = m.init(31)
    batch, _ = next(m.batches(synthetic_panel(), 31, arm))
    online, target = jax.grad(m.loss, (0, 1))(s.online, s.ema, batch, arm)
    assert np.linalg.norm(online['bank']) > 0
    assert np.linalg.norm(online['encoder']['w1']) > 0
    assert all(not a.any() for a in target.values())
    updated, value, norm, finite = m.update(s, batch, arm)
    assert finite and norm > 0 and np.isfinite(value)
    assert int(updated.opt[0].count) == 1
    for k, old in s.ema.items():
        expected = 0.99 * old + 0.01 * updated.online['encoder'][k]
        np.testing.assert_allclose(updated.ema[k], expected, atol=1e-7)
        assert not np.array_equal(updated.ema[k], old)


def test_objectives():
    s = m.init(32)
    batch = synthetic_panel()[3]
    z = m.predict_batch(s.online, batch)
    codes = m.goal_book(s.online, s.ema, 'D')
    penalty = 0.1 * np.square(np.maximum(0.1 - np.std(np.asarray(codes), 0), 0)).mean()
    for arm in ('J', 'S', 'R'):
        y = m.goal_book(s.online, s.ema, arm)[batch.successors]
        expected = np.square(np.asarray(z - y)).sum(-1).mean() + penalty
        np.testing.assert_allclose(m.loss(s.online, s.ema, batch, arm), expected, rtol=2e-6)
    goals = codes[batch.successors[:, :, -1]]
    logits = 10 * np.asarray(goals) @ np.asarray(z[:, :, -1]).swapaxes(-1, -2)
    expected = (np.logaddexp(*logits.transpose(2, 0, 1)) - logits.diagonal(axis1=1, axis2=2)).mean()
    np.testing.assert_allclose(m.loss(s.online, s.ema, batch, 'D'), expected + penalty, rtol=2e-6)
    gf, gg = jax.grad(lambda f, g: m.scores(f, g, 'D').sum(), (0, 1))(z[:, :, -1], goals)
    assert np.linalg.norm(gf) and np.linalg.norm(gg)
    changed = batch.successors.copy()
    changed[:, :, :-1] = (changed[:, :, :-1] + 1) % 8
    assert m.loss(s.online, s.ema, batch, 'D') == m.loss(
        s.online, s.ema, batch._replace(successors=changed), 'D')


def test_paired_batches_and_independent_shuffle():
    streams = [m.batches(synthetic_panel(), 31, arm) for arm in m.ARMS]
    for _ in range(20):
        (j, _), (r, _), (s, counts), (d, _) = [next(it) for it in streams]
        for a, b, c in zip(j, r, d, strict=True):
            assert a.tobytes() == b.tobytes() == c.tobytes()
        np.testing.assert_array_equal(s.x, j.x)
        np.testing.assert_array_equal(s.successors, j.successors)
        np.testing.assert_array_equal(counts, (j.actions != s.actions).sum(0))
        assert (counts > 0).all()
        np.testing.assert_array_equal(np.sort(j.actions, 0), np.sort(s.actions, 0))
    ids = np.broadcast_to(np.arange(64)[:, None, None], (64, 2, 4))
    result = m.shuffle(ids, np.random.default_rng(42))
    assert np.unique(result.reshape(64, 8), axis=1).shape[1] == 8


def test_collapse_and_missing_cells():
    raw = np.eye(8, 32)
    stats = m.geometry(raw)
    assert stats['rank'] == 7 and stats['effective'] == pytest.approx(7)
    assert stats['passed'] and stats['spread'] == pytest.approx(2)
    assert stats['variance'] == pytest.approx(7 / 256)
    assert not m.geometry(np.ones_like(raw))['passed']
    assert not m.geometry(raw * 0.1)['passed']
    line = np.tile(np.arange(8)[:, None], (1, 32))
    assert m.geometry(line)['rank'] == 1 and not m.geometry(line)['passed']
    with pytest.raises(ValueError):
        m.geometry(raw * np.nan)
    panel = synthetic_panel()
    state = m.init(31)
    bank = state.online['bank'].at[2].set(0)
    collapsed = state._replace(online=dict(state.online, bank=bank))
    assert '2' in m.diagnostics(collapsed, panel, 'S')['failures']
    panel[1] = m.Batch(*(v[12:] for v in panel[1]))
    with pytest.raises(ValueError, match='cell'):
        m.validate(panel)


def test_final_archive_and_receipt_inputs(tmp_path):
    path = tmp_path / 'final.npz'
    manifest = 'a' * 64
    with pytest.raises(ValueError, match='not final'):
        m.save_checkpoint(path, m.init(31), 'S', 31, manifest)
    steps = []
    s, report = m.fit(synthetic_panel(), 31, 'S', lambda step, metrics: steps.append(step))
    assert steps == list(range(1, 1501))
    assert set(report['history']) == {'0', '750', '1500'}
    assert len(report['changed_fractions']) == 4 and sum(report['forks'].values()) == 1500 * 64
    assert report['failures'] == report['history']['1500']['failures']
    digest = m.save_checkpoint(path, s, 'S', 31, manifest)
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    loaded = m.load_checkpoint(path, 'S', 31, manifest, digest)
    for a, b in zip(jax.tree.leaves(s), jax.tree.leaves(loaded), strict=True):
        np.testing.assert_array_equal(a, b)
    for arm, seed, mid in [('J', 31, manifest), ('S', 32, manifest), ('S', 31, 'b' * 64)]:
        with pytest.raises(ValueError, match='identity'):
            m.load_checkpoint(path, arm, seed, mid, digest)
    with np.load(path) as archive:
        altered = dict(archive)
    altered['ema_0'][0] = np.nan
    np.savez(path, **altered)
    with pytest.raises(ValueError, match='digest'):
        m.load_checkpoint(path, 'S', 31, manifest, digest)
    with pytest.raises(ValueError, match='nonfinite'):
        m.load_checkpoint(path, 'S', 31, manifest, hashlib.sha256(path.read_bytes()).hexdigest())
