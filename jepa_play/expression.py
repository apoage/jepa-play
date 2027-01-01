"""Asynchronous latent-driven visual expression stream (J25).

Decouples text segment production from RGB tile rendering using a small
dedicated FIFO worker thread and immutable latent snapshots.

Memory / backlog tradeoff:
- The FIFO queue is unbounded by default so the text producer never blocks on
  the renderer, preserving text latency under bursts. In long-running sessions,
  callers can set ``keep_tiles=False`` to retain only ``(query_id,
  segment_index, digest)`` instead of full RGB arrays, bounding retained memory
  to O(segments) metadata rather than O(segments * H * W * 3) bytes.
- A bounded ``max_queue`` is not enforced by default because blocking the text
  producer would violate the asynchronous rendering requirement; callers that
  need backpressure should monitor ``pending_count`` between queries.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import queue
import threading
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class TextSegment:
    """One emitted text segment tied to a query, sequence index, and step."""

    query_id: int
    segment_index: int
    text: str
    action: int | None
    key: str
    returned: str | None
    is_unknown: bool


@dataclass(frozen=True)
class RenderedTile:
    """Metadata (and optional RGB pixels) for one rendered latent tile."""

    query_id: int
    segment_index: int
    digest: str
    rgb: np.ndarray | None = None


class LatentVisualRenderer:
    """Fast, deterministic numpy RGB tile renderer seeded from a latent vector."""

    def __init__(self, latent_dim: int, size: int = 16, seed: int = 25):
        if latent_dim <= 0:
            raise ValueError(f"latent_dim must be positive, got {latent_dim}")
        if size < 16:
            raise ValueError(f"size must be >= 16, got {size}")
        self.latent_dim = int(latent_dim)
        self.size = int(size)
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)
        # Precomputed colorful spatial bases: (latent_dim, size * size * 3)
        grid = np.linspace(-1.0, 1.0, self.size, dtype=np.float32)
        yy, xx = np.meshgrid(grid, grid, indexing="ij")
        bases = []
        for _ in range(self.latent_dim):
            freq_x = rng.uniform(1.0, 4.0)
            freq_y = rng.uniform(1.0, 4.0)
            phase = rng.uniform(0.0, 2.0 * np.pi)
            color = rng.normal(0.0, 1.0, size=3).astype(np.float32)
            color /= max(float(np.linalg.norm(color)), 1e-6)
            pattern = np.sin(np.pi * (freq_x * xx + freq_y * yy) + phase)
            tile = pattern[:, :, None] * color[None, None, :]
            bases.append(tile.reshape(-1))
        self._bases = np.stack(bases, axis=0).astype(np.float32)
        self._bias = rng.uniform(-0.25, 0.25, size=(self.size * self.size * 3,)).astype(np.float32)

    def render(self, latent: np.ndarray) -> np.ndarray:
        """Render an immutable 1-D latent vector into a uint8 (H, W, 3) RGB tile."""
        vec = np.asarray(latent, dtype=np.float32).reshape(-1)
        if vec.shape[0] != self.latent_dim:
            raise ValueError(f"expected latent_dim={self.latent_dim}, got {vec.shape[0]}")
        # Fast vectorized projection + smooth bounded nonlinearity -> [0, 255].
        raw = vec @ self._bases + self._bias
        rgb = (0.5 + 0.5 * np.tanh(raw * 1.5)) * 255.0
        return np.clip(rgb, 0.0, 255.0).astype(np.uint8).reshape(self.size, self.size, 3)


def tile_digest(rgb: np.ndarray) -> str:
    """Short deterministic content digest for an RGB uint8 tile."""
    return hashlib.blake2b(np.ascontiguousarray(rgb).tobytes(), digest_size=8).hexdigest()


_SENTINEL = object()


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


class ExpressionStream:
    """Dedicated single-worker FIFO stream for asynchronous latent tile rendering."""

    def __init__(
        self,
        render_fn: Callable[[np.ndarray], np.ndarray],
        *,
        keep_tiles: bool = True,
        sink: Callable[[RenderedTile], None] | None = None,
    ):
        self._render_fn = render_fn
        self.response_ids = ResponseIds()
        self._sink = sink
        self._keep_tiles = bool(keep_tiles)
        self._queue: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._results: list[RenderedTile] = []
        self._errors: list[BaseException] = []
        self._closed = False
        self._worker = threading.Thread(
            target=self._run, name="jepa-expression-worker", daemon=True
        )
        self._worker.start()

    @property
    def pending_count(self) -> int:
        return self._queue.qsize()

    def submit(self, query_id: int, segment_index: int, latent: np.ndarray) -> None:
        """Enqueue an immutable snapshot of ``latent`` without waiting on the renderer."""
        if self._closed:
            raise RuntimeError("ExpressionStream is closed")
        snapshot = np.array(latent, dtype=np.float32, copy=True)
        snapshot.setflags(write=False)
        self._queue.put((int(query_id), int(segment_index), snapshot))

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is _SENTINEL:
                self._queue.task_done()
                break
            query_id, segment_index, snapshot = item
            try:
                rgb = np.asarray(self._render_fn(snapshot), dtype=np.uint8)
                digest = tile_digest(rgb)
                # Deliver on the FIFO worker, outside the results lock, before optional eviction.
                if self._sink is not None:
                    self._sink(RenderedTile(query_id, segment_index, digest, rgb))
                tile = RenderedTile(
                    query_id=query_id,
                    segment_index=segment_index,
                    digest=digest,
                    rgb=rgb if self._keep_tiles else None,
                )
                with self._lock:
                    self._results.append(tile)
            except BaseException as exc:  # pragma: no cover - surfaced on drain/close
                with self._lock:
                    self._errors.append(exc)
            finally:
                self._queue.task_done()

    def _raise_if_errors(self) -> None:
        with self._lock:
            if self._errors:
                first = self._errors[0]
                self._errors.clear()
                raise first

    def drain(self) -> list[RenderedTile]:
        """Wait for all queued items to finish and surface any worker failure."""
        self._queue.join()
        self._raise_if_errors()
        return self.results()

    def close(self) -> list[RenderedTile]:
        """Orderly shutdown: drain queue, stop worker thread, and surface failures."""
        if not self._closed:
            self._closed = True
            self._queue.put(_SENTINEL)
            self._worker.join()
        self._raise_if_errors()
        return self.results()

    def results(self) -> list[RenderedTile]:
        """Return a snapshot list of rendered tiles so far."""
        with self._lock:
            return list(self._results)

    def __enter__(self) -> ExpressionStream:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
