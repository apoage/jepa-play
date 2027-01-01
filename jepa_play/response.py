"""Bind response text to its actual conditioning state before delivery.

This is an integration primitive, not evidence that any particular emitter is
wired. Stream-scoped IDs keep text and tiles paired across wrapper invocations.
"""
import atexit
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from itertools import count
from threading import Lock
from typing import Callable

import numpy as np

from jepa_play.expression import ExpressionStream as BaseStream, LatentVisualRenderer
from jepa_play.expression_live import ExpressionStream, ResponseIds


@dataclass(frozen=True)
class ResponseSegment:
    response_id: int
    segment_index: int
    text: str
    source: str
    authorship: str


def _ids_for(stream):
    if stream is None:
        return _off_ids.get()
    ids = getattr(stream, 'response_ids', None)
    if ids is None and isinstance(stream, BaseStream):
        # Older callers supply a J25 stream. Reserve IDs on that instance only,
        # not on temporary decision buffers or the frozen class.
        with _lock:
            ids = vars(stream).setdefault('response_ids', ResponseIds())
    return ids


def emit_response_segment(stream: BaseStream | None, *, response_id: int,
                          segment_index: int, text: str, latent, source: str,
                          authorship: str, deliver: Callable[[ResponseSegment], None]):
    """Queue the actual state before delivering text; never drain here.

    ``stream=None`` is an explicit renderer-off control, not a visual response.
    Caller-provided integer response IDs must remain unique across responses.
    """
    if not isinstance(response_id, int) or isinstance(response_id, bool):
        raise TypeError("response_id must be an integer")
    if not isinstance(segment_index, int) or isinstance(segment_index, bool) or segment_index < 0:
        raise ValueError("segment_index must be a nonnegative integer")
    if not isinstance(text, str) or not source or not authorship:
        raise ValueError("text, source and authorship are required")
    if latent is None:
        raise ValueError("an actual conditioning state is required")
    state = np.asarray(latent, dtype=np.float32)
    if state.ndim != 1 or not state.size:
        raise ValueError("latent must be a nonempty vector")
    segment = ResponseSegment(response_id, segment_index, text, source, authorship)
    # Temporary decision buffers are not delivery streams; their contents may
    # be replaced by an abstention before submission to the actual stream.
    ids = _ids_for(stream)
    if ids is not None:
        ids.accept(response_id, segment_index)
    if stream is not None:
        stream.submit(response_id, segment_index, state)
    deliver(segment)
    return segment


# Omitted stream means live, unlike an explicit None (the ablation). Legacy
# batch APIs return only predictions, so expose their side channel separately.
AUTO = object()
_output = ContextVar('response_output', default=(AUTO, None))
_off_ids = ContextVar('off_response_ids', default=None)
_unscoped_ids = count(-1, -1)  # explicit off without a session, or a temporary buffer
_default = None
_lock = Lock()


@lru_cache(maxsize=8)
def _renderer(width):
    return LatentVisualRenderer(width)


def render_state(state):
    return _renderer(len(state)).render(state)


def default_stream():
    """Shared digest stream for legacy APIs; explicit sessions own their drain."""
    global _default
    with _lock:
        if _default is None:
            _default = ExpressionStream(render_state, keep_tiles=False)
            atexit.register(_default.close)
        return _default


@contextmanager
def response_output(stream, deliver=None):
    """Bind nested evaluation calls without changing pack or scorer signatures."""
    token = _output.set((stream, deliver))
    off = _off_ids.set(ResponseIds() if stream is None else None)
    try:
        yield
    finally:
        _off_ids.reset(off)
        _output.reset(token)


def resolve_stream(stream):
    if stream is AUTO:
        stream = _output.get()[0]
    return default_stream() if stream is AUTO else stream


def next_response_id(stream=AUTO):
    stream = resolve_stream(stream)
    ids = _ids_for(stream)
    return ids.allocate(batch=True) if ids is not None else next(_unscoped_ids)


def emit_sentences(texts, states, source, authorship='model'):
    """Independent examples: one response per row, not one padded chunk."""
    stream = resolve_stream(AUTO)
    deliver = _output.get()[1]
    result = []

    def send(segment):
        result.append(segment.text)
        if deliver is not None:
            deliver(segment)

    for text, state in zip(texts, states, strict=True):
        emit_response_segment(stream, response_id=next_response_id(stream), segment_index=0,
                              text=str(text), latent=state, source=source,
                              authorship=authorship, deliver=send)
    return result


def emit_step(stream, seg, state, emit_text):
    """Preserve navigator metadata and the caller's existing step callback."""
    def deliver(block):
        if isinstance(stream, DecisionStream):
            stream.blocks.append(block)
        if emit_text is not None:
            emit_text(seg)

    return emit_response_segment(resolve_stream(stream), response_id=int(seg.query_id),
                                 segment_index=int(seg.segment_index), text=seg.text,
                                 latent=state, source='navigator', authorship='host', deliver=deliver)


class DecisionStream:
    """Carry the last actual step state into extra terminal wording, including retries."""

    def __init__(self, render, *, keep_tiles=True):
        # A scoped caller (including the off control) owns the final drain.
        stream = _output.get()[0]
        self.owned = stream is AUTO
        self.stream = ExpressionStream(render, keep_tiles=keep_tiles) if self.owned else stream
        self.response_ids = _ids_for(self.stream)
        self.query_id = self.response_ids.allocate()
        self.last = None
        self.blocks = []

    def submit(self, query_id, segment_index, latent):
        self.last = int(query_id), int(segment_index), np.array(latent, copy=True)
        if self.stream is not None:
            self.stream.submit(query_id, segment_index, latent)

    def say(self, text, write):
        if self.last is None:
            raise RuntimeError('terminal wording requires a decision state')
        query, index, state = self.last

        def deliver(segment):
            nonlocal result
            self.blocks.append(segment)
            result = write(segment.text)

        result = None
        emit_response_segment(self, response_id=query, segment_index=index + 1,
                              text=text, latent=state, source='decision', authorship='host',
                              deliver=deliver)
        return result  # input_fn returns the choice; EOF still leaves the prompt paired

    def close(self):
        return self.stream.close() if self.owned else []
