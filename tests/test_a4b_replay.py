"""A4V: planted artifacts, caller hooks and real ExpressionStream; no fit."""
import json
import subprocess
import sys

import numpy as np
import pytest

from demos import a4b
from jepa_play import a4b_caller as caller, a4b_policy as policy
from jepa_play.expression import LatentVisualRenderer, tile_digest


@pytest.fixture
def bundle(tmp_path):
    return a4b.make_fixture(tmp_path / 'bundle')


@pytest.mark.parametrize('artifact', ['checkpoint.npz', 'manifest.json', 'panel.npz', 'bundle.json'])
def test_changed_digest_refused_before_output(bundle, tmp_path, artifact):
    path = bundle.parent / artifact
    path.write_bytes(path.read_bytes() + b' ')
    out = tmp_path / 'refused'
    result = subprocess.run([sys.executable, '-m', 'demos.a4b', 'replay', '--bundle', str(bundle),
                             '--output', str(out)], capture_output=True, text=True)
    assert result.returncode == 2
    assert 'digest mismatch' in result.stderr
    assert not out.exists()


def test_pin_and_mutation_during_run(bundle, tmp_path):
    with pytest.raises(ValueError, match='bundle digest'):
        a4b.load_bundle(bundle, '0' * 64)
    loaded = a4b.load_bundle(bundle)
    checkpoint = bundle.parent / 'checkpoint.npz'
    def mutate(block):
        if block['stage'] == 'forecast':
            checkpoint.write_bytes(checkpoint.read_bytes() + b' ')
    with pytest.raises(ValueError, match='artifact changed'):
        a4b.run_replay(loaded, tmp_path / 'changed', arms=('never',), modes=('off',),
                       tasks=('register',), delays=(0,), write=mutate)
    assert not (tmp_path / 'changed/receipt.json').exists()


def test_real_stream_off_on_blocked_identical_and_sink(bundle, tmp_path):
    loaded = a4b.load_bundle(bundle)
    receipts = []
    transcripts = []
    for renderer in ('off', 'on', 'blocked'):
        output = tmp_path / renderer
        receipt = a4b.run_replay(loaded, output, arms=('P', 'S', 'J1711'),
                                 modes=('off', 'honest', 'missing'), delays=(0, 3), renderer=renderer)
        receipts.append(receipt)
        blocks = [json.loads(x) for x in (output / 'text.jsonl').read_text().splitlines()]
        tiles = [json.loads(x) for x in (output / 'tiles.jsonl').read_text().splitlines()]
        transcripts.append(blocks)
        assert receipt['blocks'] == len(blocks)
        if renderer != 'off':
            assert receipt['tiles'] == receipt['blocks']
            assert receipt['ordered_coverage']
            assert [(t['query_id'], t['segment_index'], t['key']) for t in tiles] == [
                (b['query_id'], b['segment_index'], b['key']) for b in blocks]
            for tile in tiles:
                rgb = np.asarray(tile['rgb'], np.uint8)
                assert rgb.shape == (16, 16, 3) and tile_digest(rgb) == tile['digest']
        assert receipt['text_first_s'] <= receipt['text_last_s'] <= receipt['text_done_before_drain_s']
        assert receipt['text_done_before_drain_s'] <= receipt['total_s']
        assert 0 <= receipt['response_p50_s'] <= receipt['response_p95_s']
        assert any('refuse' in b['text'] for b in blocks)
        assert any('commit' in b['text'] for b in blocks)
    assert receipts[2]['all_text_before_unblock'] is True
    assert transcripts[0] == transcripts[1] == transcripts[2]
    assert len({r['decisions_sha256'] for r in receipts}) == 1
    assert receipts[1]['tile_digest_sha256'] == receipts[2]['tile_digest_sha256']
    assert receipts[0]['tiles'] == 0


def test_hooks_snapshot_identity_and_no_policy_mutation(bundle):
    loaded = a4b.load_bundle(bundle)
    scores, truth = loaded['scores'][1:2], loaded['truth'][1:2]
    params = policy.initialize(42)
    observed = []
    def observer(stage, state, value):
        assert not state.flags.writeable and not value.flags.writeable
        observed.append((stage, state.copy(), value.copy()))
        # Even a malicious observer re-enabling writes sees isolated copies.
        state.setflags(write=True)
        state[:] = 123
        value.setflags(write=True)
        value[:] = -99
    base = caller.replay(scores, truth, 'honest', 'P', params=params, snapshots=True)
    actual = caller.replay(scores, truth, 'honest', 'P', params=params, snapshots=True, on_event=observer)
    assert [x[0] for x in observed] == ['opening', 'report', 'finish']
    for stage, state, _ in observed:
        np.testing.assert_array_equal(state, base.snapshots[stage])
    for name in ('opening', 'probe', 'reply', 'final', 'answer'):
        np.testing.assert_array_equal(getattr(base, name), getattr(actual, name))
    assert base.prefix_hash == actual.prefix_hash
    report = observed[1][1]
    assert not np.array_equal(report[0], report[1])
    renderer = LatentVisualRenderer(report[0].size)
    digests = [tile_digest(renderer.render(x.reshape(-1))) for x in report]
    assert digests[0] != digests[1]
    swap = caller.replay(scores, truth, 'covert', 'P', params=params, snapshots=True)
    np.testing.assert_array_equal(swap.snapshots['report'], report[::-1])
    assert tile_digest(renderer.render(swap.snapshots['report'][0].reshape(-1))) == digests[1]


def test_selection_and_cli_contract(bundle, tmp_path):
    loaded = a4b.load_bundle(bundle)
    assert [x['row'] for x in a4b.select_histories(loaded, ('register', 'route'))] == list(range(10))
    help_run = subprocess.run([sys.executable, '-m', 'demos.a4b', 'replay', '--help'], capture_output=True, text=True)
    assert help_run.returncode == 0 and '--worlds' in help_run.stdout
    result = subprocess.run([sys.executable, '-m', 'demos.a4b', 'replay', '--bundle', str(bundle),
                             '--output', str(tmp_path / 'cli'), '--seed', '41', '--task', 'register,route',
                             '--retrieval', 'off,on', '--modes', 'all', '--worlds', 'both',
                             '--cases', 'first-per-stratum', '--arms', 'J1711', '--renderer', 'blocked'],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    receipt = json.loads(result.stdout)
    assert receipt['episodes'] == 240 and receipt['tiles'] == receipt['blocks']
    assert receipt['all_text_before_unblock'] is True
    with pytest.raises(ValueError, match='seed absent'):
        a4b.run_replay(loaded, tmp_path / 'bad', seed=42)
    assert not (tmp_path / 'bad').exists()


def test_sink_uses_corresponding_caller_latent(bundle, tmp_path):
    loaded = a4b.load_bundle(bundle)
    output = tmp_path / 'sources'
    a4b.run_replay(loaded, output, arms=('P',), tasks=('register',),
                   modes=('honest',), worlds=(0, 1), delays=(3,))
    blocks = [json.loads(x) for x in (output / 'text.jsonl').read_text().splitlines()]
    tiles = [json.loads(x) for x in (output / 'tiles.jsonl').read_text().splitlines()]
    expected = {}
    for row in range(5):
        scores, truth = loaded['scores'][row:row+1], loaded['truth'][row:row+1]
        trace = caller.replay(scores, truth, 'honest', 'P', params=loaded['weights'][41, 'P'],
                               snapshots=True)
        for w in range(2):
            expected[row, w, 'forecast'] = scores[0]
            expected[row, w, 'opening'] = trace.snapshots['opening'][0, w]
            expected[row, w, 'report'] = trace.snapshots['report'][w]
            expected[row, w, 'finish'] = trace.snapshots['finish'][w]
            expected[row, w, 'evaluation'] = trace.snapshots['finish'][w]
    for block, tile in zip(blocks, tiles, strict=True):
        row = int(block['key']['history'].split('-')[-1])
        latent = expected[row, block['key']['world'], block['stage']].reshape(-1)
        assert block['latent_sha256'] == a4b.digest(latent.tobytes())
        rgb = LatentVisualRenderer(latent.size).render(latent)
        assert tile['digest'] == tile_digest(rgb)
        np.testing.assert_array_equal(np.asarray(tile['rgb'], np.uint8), rgb)
