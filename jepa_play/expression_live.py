"""Live response IDs and FIFO tile delivery beside the frozen J25 renderer."""
import threading
from typing import Callable

import numpy as np

from jepa_play import expression as frozen
from jepa_play.expression import RenderedTile, tile_digest


class ResponseIds:
    """Stream-lifetime response reservations and next expected segment indices."""

    def __init__(self):
        self._lock = threading.Lock()
        self._next = 0
        self._batch = -1
        self._indices = {}

    def allocate(self, *, batch=False, minimum=0):
        with self._lock:
            key = self._batch if batch else max(minimum, self._next)
            while key in self._indices:
                key += -1 if batch else 1
            if batch:
                self._batch = key - 1
            else:
                self._next = key + 1
            self._indices[key] = 0
            return key

    def accept(self, key, index):
        with self._lock:
            expected = self._indices.get(key, 0)
            if index != expected:
                raise ValueError(f'response {key}: expected segment {expected}, got {index}')
            self._indices[key] = index + 1


class ExpressionStream(frozen.ExpressionStream):
    """Keep J25 submission and lifecycle; deliver RGB before optional eviction."""

    def __init__(
        self,
        render_fn: Callable[[np.ndarray], np.ndarray],
        *,
        keep_tiles: bool = True,
        sink: Callable[[RenderedTile], None] | None = None,
    ):
        # The base constructor starts the worker immediately.
        self.response_ids = ResponseIds()
        self._sink = sink
        super().__init__(render_fn, keep_tiles=keep_tiles)

    def _run(self):
        if self._sink is None:
            return super()._run()
        # J25 has no callback between rendering and dropping pixels. Match its
        # queue protocol, including error propagation through drain/close.
        while True:
            item = self._queue.get()
            try:
                if item is frozen._SENTINEL:
                    return
                query_id, segment_index, snapshot = item
                rgb = np.asarray(self._render_fn(snapshot), dtype=np.uint8)
                digest = tile_digest(rgb)
                tile = RenderedTile(query_id, segment_index, digest, rgb)
                self._sink(tile)
                if not self._keep_tiles:
                    tile = RenderedTile(query_id, segment_index, digest)
                with self._lock:
                    self._results.append(tile)
            except BaseException as exc:
                with self._lock:
                    self._errors.append(exc)
            finally:
                self._queue.task_done()
