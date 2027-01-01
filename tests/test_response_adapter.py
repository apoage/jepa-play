from threading import Event

import numpy as np
import pytest

from jepa_play.expression import LatentVisualRenderer, tile_digest
from jepa_play.expression_live import ExpressionStream
from jepa_play.response import emit_response_segment


def test_legacy_stream_shares_ids_across_live_wrappers():
    from jepa_play.expression import ExpressionStream as LegacyStream
    from jepa_play.response import DecisionStream, next_response_id, response_output

    with LegacyStream(LatentVisualRenderer(3).render) as stream:
        assert not hasattr(stream, 'response_ids')
        for index in range(2):
            with response_output(stream):
                assert DecisionStream(None).query_id == index
                assert next_response_id() == -1 - index


def test_response_adapter_blocked_renderer_and_snapshot():
    entered, release = Event(), Event()
    renderer = LatentVisualRenderer(3)

    def blocked(state):
        entered.set()
        if not release.wait(5):
            raise TimeoutError('renderer not released')
        return renderer.render(state)

    original = [np.array([1., 2., 3.]), np.array([3., 2., 1.])]
    expected = [tile_digest(renderer.render(z)) for z in original]
    text = []
    stream = ExpressionStream(blocked)
    try:
        for i, state in enumerate(original):
            emit_response_segment(stream, response_id=8, segment_index=i, text=str(i),
                                  latent=state, source='fixture', authorship='host',
                                  deliver=text.append)
            state[:] = 0
        assert entered.wait(1)
        assert [x.text for x in text] == ['0', '1']
        assert stream.results() == []
    finally:
        release.set()
        result = stream.close()
    assert [(t.query_id, t.segment_index, t.digest) for t in result] == [
        (8, i, digest) for i, digest in enumerate(expected)]


def test_duplicate_and_gap_rejected_before_delivery():
    text, sink = [], []
    with ExpressionStream(LatentVisualRenderer(3).render, sink=sink.append) as stream:
        def send(index):
            emit_response_segment(stream, response_id=0, segment_index=index, text=str(index),
                                  latent=np.ones(3), source='fixture', authorship='host',
                                  deliver=text.append)
        send(0)
        for invalid in (0, 2):
            with pytest.raises(ValueError, match='expected segment 1'):
                send(invalid)
        send(1)
    assert [(b.response_id, b.segment_index) for b in text] == [(0, 0), (0, 1)]
    assert [(t.query_id, t.segment_index) for t in sink] == [(0, 0), (0, 1)]


def test_response_adapter_off_parity_and_no_fabricated_latent():
    text = []
    emit_response_segment(None, response_id=2, segment_index=0, text='cannot tell',
                          latent=np.ones(3), source='fixture', authorship='host',
                          deliver=text.append)
    assert text[0].text == 'cannot tell'
    with pytest.raises(ValueError, match='actual conditioning'):
        emit_response_segment(None, response_id=2, segment_index=1, text='answer',
                              latent=None, source='fixture', authorship='host',
                              deliver=text.append)
    assert len(text) == 1


def test_plan_emitter_off_on_blocked():
    from experiments.plan_stream import _emit_segment

    entered, release = Event(), Event()
    renderer = LatentVisualRenderer(3)
    latents = [np.array([1., 2., 3.]), np.array([3., 2., 1.])]
    expected = [tile_digest(renderer.render(z)) for z in latents]

    def blocked(z):
        entered.set()
        if not release.wait(5):
            raise TimeoutError('renderer not released')
        return renderer.render(z)

    transcripts = []
    for mode in ('off', 'on', 'blocked'):
        stream = None if mode == 'off' else ExpressionStream(
            blocked if mode == 'blocked' else renderer.render)
        segments, states, delivered = [], [], []
        try:
            for i, latent in enumerate(latents):
                _emit_segment(segments, states, stream, query_id=42, segment_index=i,
                              text=('step', 'refuse')[i], action=None, key='', returned=None,
                              is_unknown=bool(i), latent=latent, on_text=delivered.append)
            transcripts.append(delivered)
            assert delivered == segments and len(states) == 2
            if mode == 'blocked':
                assert entered.wait(1) and not stream.results()
        finally:
            release.set()
            if stream is not None:
                tiles = stream.close()
                assert [(t.query_id, t.segment_index, t.digest) for t in tiles] == [
                    (42, i, digest) for i, digest in enumerate(expected)]
        release.clear()
    assert transcripts[0] == transcripts[1] == transcripts[2]
