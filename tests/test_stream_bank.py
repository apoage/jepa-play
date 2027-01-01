from threading import Event
import json
import sys

import numpy as np
import pytest

import jepa_play.stream_bank as bank
from jepa_play.stream_bank import (Cell, FixtureStream, StreamRejected, cell_grid,
                                   emit_blocks, fixture, measure, render, verify)


def sample():
    z = fixture(Cell(128, 'fp32', 'normal', 8, 1, 'steady', 'contiguous'), 8)
    return list(range(8)), z


def test_grid():
    grid = cell_grid()
    assert len(grid) == 768 and len(set(grid)) == len(grid)
    assert {c.block for c in grid} == {1, 4, 16, 64}


def test_corruption_and_immutable_snapshot():
    ids, z = sample()
    z = z.copy()
    original = z.copy()
    s = FixtureStream(ids, z, batch_limit=8, ceiling_bytes=100000)
    z[:] = 0
    actual = s.drain()
    assert verify(ids, original, actual)['ordered_coverage']
    assert not verify(ids, original, actual[:-1])['ordered_coverage']
    assert not verify(ids, original, actual[::-1])['ordered_coverage']
    aliased = actual.copy()
    aliased[1] = (aliased[1][0], aliased[0][1])
    assert actual[1][1] != actual[0][1]
    assert not verify(ids, original, aliased)['ordered_coverage']


def test_stall_and_cancel():
    ids, z = sample()
    entered, release = Event(), Event()
    def blocked(x):
        entered.set()
        assert release.wait(5)
        return render(x)
    s = FixtureStream(ids, z, batch_limit=8, ceiling_bytes=100000,
                      output_slots=1, render_fn=blocked)
    assert entered.wait(2)
    try:
        with pytest.raises(TimeoutError):
            s.drain(.01)
        assert not s.cancel(timeout=.01)
    finally:
        release.set()
    assert s.cancel() and not s._out
    with pytest.raises(RuntimeError, match='cancelled'):
        s.drain()


def test_over_budget_and_render_contract():
    ids, z = sample()
    with pytest.raises(StreamRejected, match='reservation'):
        FixtureStream(ids, z, batch_limit=1, ceiling_bytes=1)
    s = FixtureStream(ids, z, batch_limit=1, ceiling_bytes=100000,
                      render_fn=lambda x: np.zeros(129, dtype=np.uint8))
    with pytest.raises(ValueError, match='renderer output'):
        s.drain()


def test_full_output_blocks_worker_and_drains_without_loss():
    ids, z = sample()
    second = Event()
    calls = []
    def drawing(x):
        calls.append(1)
        if len(calls) == 2:
            second.set()
        return render(x)
    s = FixtureStream(ids, z, batch_limit=1, ceiling_bytes=100000,
                      output_slots=1, render_fn=drawing)
    assert second.wait(2)
    assert len(calls) == 2 and len(s._out) == 1
    assert verify(ids, z, s.drain())['ordered_coverage']
    assert s.max_backlog <= 1


@pytest.mark.parametrize('mode', ['normal', 'slow'])
def test_warmed_measurement(mode, monkeypatch):
    c = Cell(128, 'bf16', mode, 1, 4, 'burst', 'strided')
    order = []
    trial = bank._trial

    def trace(*args):
        order.append(args[2])
        return trial(*args)

    monkeypatch.setattr(bank, '_trial', trace)
    r = measure(c, count=8, repeats=2, default_device=True)
    assert order == ['off', mode, 'blocked'] * 2 + [mode, 'blocked', 'off']
    assert all(v['identical_text_decisions'] for v in r['measurements'].values())
    assert all(v['all_repeats_coverage'] for k, v in r['measurements'].items() if k != 'off')
    assert r['measurements']['blocked']['max_output_backlog'] <= 1


def test_batch_dispatch_and_tail(monkeypatch):
    calls = []
    compiled = bank._tiles

    def trace(x):
        calls.append((x.device.platform, x.shape))
        return compiled(x)

    monkeypatch.setattr(bank, '_tiles', trace)
    c = Cell(256, 'bf16', 'normal', 8, 64, 'burst', 'strided')
    z = fixture(c, 19)
    assert not z.flags.c_contiguous
    s = FixtureStream(range(19), z, batch_limit=8)
    assert verify(range(19), z, s.drain(5))['ordered_coverage']
    assert calls == [('cpu', (8, 256))] * 2 + [('cpu', (3, 256))]


def test_block_writes_complete_with_stalled_renderer():
    entered, release = Event(), Event()
    c = Cell(128, 'fp32', 'normal', 1, 16, 'steady', 'contiguous')
    z = fixture(c, 7)
    text = []

    def draw(batch):
        entered.set()
        assert release.wait(5)
        return render(batch)

    def write(row):
        if row[0] == 1:
            assert entered.wait(1)
        text.append(row)

    s = FixtureStream(range(7), z, batch_limit=1, staged=True, render_fn=draw)
    try:
        emit_blocks(c, z, write, s)
        assert [i for i, _, _ in text] == list(range(7))
        assert all(len(t.split()) == 16 for _, t, _ in text)
        assert not s._out and not s._done
    finally:
        release.set()
    assert verify(range(7), z, s.drain(2))['ordered_coverage']


def test_publish_flush_and_immutable_pixels():
    ids, z = sample()
    s = FixtureStream(ids, z, batch_limit=1, staged=True)
    with pytest.raises(ValueError):
        s.publish(1)
    s.publish(0)
    i, pixels = s.receive(2)
    assert i == 0 and isinstance(pixels, bytes) and pixels == render(z[0]).tobytes()
    s.publish(1)
    with pytest.raises(TimeoutError):
        s.drain(.05)
    for i in ids[2:]:
        s.publish(i)
    assert verify(ids[1:], z[1:], s.drain(2))['ordered_coverage']


def test_policy_caps_and_cancel_full_queue():
    ids, z = sample()
    policy = bank.POLICIES['cpu']
    for kwargs in [dict(batch_limit=policy.batch + 1), dict(batch_limit=1, output_slots=policy.slots + 1)]:
        with pytest.raises(StreamRejected):
            FixtureStream(ids, z, **kwargs)
    oversized = np.broadcast_to(z[0], (policy.payload_bytes // z[0].nbytes, z.shape[1]))
    with pytest.raises(StreamRejected):
        FixtureStream(range(len(oversized)), oversized, batch_limit=1, ceiling_bytes=10**9)
    exact = z.nbytes + (6 * 8 + 1) * 128
    with pytest.raises(StreamRejected):
        FixtureStream(ids, z, batch_limit=8, ceiling_bytes=exact - 1)
    s = FixtureStream(ids, z, batch_limit=8, ceiling_bytes=exact)
    with s._cv:
        assert s._cv.wait_for(lambda: len(s._out) == 1, 2)
    assert s.cancel() and not s._out
    with pytest.raises(RuntimeError, match='cancelled'):
        s.receive()


def test_stalled_consumer_does_not_gate_text():
    c = Cell(128, 'fp32', 'normal', 1, 4, 'burst', 'contiguous')
    ids, z = sample()
    stream = FixtureStream(ids, z, batch_limit=1, staged=True)
    records = []

    def write(row):
        if row[0] == 1:
            with stream._cv:
                assert stream._cv.wait_for(lambda: len(stream._out) == 1, 2)
        records.append(row)

    emit_blocks(c, z, write, stream)
    assert len(records) == len(ids) and not stream._done
    assert verify(ids, z, stream.drain(2))['ordered_coverage']


def test_receipt_preserves_completed_cells_on_rejection(tmp_path, monkeypatch):
    output = tmp_path / 'shard.json'
    monkeypatch.setattr(sys, 'argv', ['stream_bank', '--output', str(output),
                        '--indices', '0,64,384,767', '--ceiling-bytes', '10000', '--repeats', '1'])
    with pytest.raises(StreamRejected):
        bank.main()
    receipt = json.loads(output.read_text())
    assert [row['index'] for row in receipt['cells']] == [0, 64]
    assert receipt['missing'] == [384, 767] and 'reservation' in receipt['error']
    assert len({row['transcript_sha256'] for row in receipt['cells']}) == 1
