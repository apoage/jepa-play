"""G8 / FB build: fixture-only bounded visual streams, not a response adapter.

The caller reserves a whole finite stream before emitting text. Rejection is
explicit and occurs before emission; accepted streams never drop tiles. The
ceiling accounts for owned input snapshots and output payloads, not Python,
JAX runtime, renderer temporaries, allocator caches, or consumer-owned copies.
A stalled consumer blocks only the worker. Cancellation is cooperative: an
in-progress renderer call must return before close can join its thread.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields
from functools import partial
import hashlib
import itertools
import json
import resource
import threading
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jepa_play.expression import tile_digest


@dataclass(frozen=True)
class Cell:
    width: int
    dtype: str
    renderer: str
    batch: int
    block: int
    traffic: str
    layout: str


def cell_grid():
    axes = json.loads(Path(__file__).with_name('stream_bank_grid.json').read_text())
    return [Cell(*x) for x in itertools.product(*(axes[f.name] for f in fields(Cell)))]


def fixture(cell, count=16, *, device=None):
    """One fixed linear state at the last token of each of count blocks."""
    device = device if device is not None else jax.devices('cpu')[0]
    dtype = jnp.float32 if cell.dtype == 'fp32' else jnp.bfloat16
    with jax.default_device(device):
        pos = (jnp.arange(count) + 1) * cell.block - 1
        # Coprime periods keep the 128+tail probe from repeating every 97 rows.
        column = jnp.arange(cell.width)
        period = jnp.where(column % 2, 97, 89)
        x = ((pos[:, None] * cell.width + column) % period - 48) / 97
        w = jnp.eye(cell.width, dtype=dtype) * jnp.asarray(0.75, dtype=dtype)
        z = np.asarray(jax.device_get(jnp.tanh(x.astype(dtype) @ w)), dtype=np.float32)
    if cell.layout == 'strided':
        storage = np.empty((count, cell.width * 2), dtype=np.float32)
        storage[:, ::2] = z
        z = storage[:, ::2]
    return z


def render(z):
    # Compact fixture tile: depends on all components, with no identity input.
    a = np.asarray(z, dtype=np.float32)
    return np.clip((np.tanh(a) + 1) * 127.5, 0, 255).astype(np.uint8)


class StreamRejected(ValueError):
    pass


@dataclass(frozen=True)
class Policy:
    batch: int
    payload_bytes: int
    slots: int


# Provisional admission limits, not claims about available hardware memory.
POLICIES = {'cpu': Policy(128, 8 << 20, 32), 'gpu': Policy(128, 16 << 20, 128),
            'tpu': Policy(32, 8 << 20, 32)}


def _reserve(policy, count, width, batch, slots, ceiling):
    # Host fp32 snapshot, device fp32 input + u8 output, host u8 result,
    # queued independent u8 copies. Consumer takes ownership on dequeue.
    size = width * (4 * count + 6 * min(batch, count) + slots)
    limit = policy.payload_bytes if ceiling is None else min(policy.payload_bytes, ceiling)
    if size > limit:
        raise StreamRejected(f'reservation {size} exceeds ceiling {limit}')
    return size


@jax.jit
def _tiles(batch):
    return jnp.clip((jnp.tanh(batch) + 1) * 127.5, 0, 255).astype(jnp.uint8)


def render_batch(batch, device):
    # One dispatch per full or tail shape; synchronize before reusing the budget.
    return np.asarray(jax.device_get(_tiles(jax.device_put(batch, device))))


class FixtureStream:
    """One admitted finite stream, FIFO, single worker, bounded output queue."""
    def __init__(self, ids, latents, *, batch_limit, ceiling_bytes=None, output_slots=1,
                 device=None, render_fn=None, staged=False):
        self.device = device if device is not None else jax.devices('cpu')[0]
        policy = POLICIES.get(self.device.platform)
        if not policy or batch_limit > policy.batch or output_slots > policy.slots:
            raise StreamRejected('unsupported backend or batch/queue limit exceeded')
        if batch_limit < 1 or output_slots < 1:
            raise ValueError('positive batch limit and output slots required')
        ids = tuple(ids)
        a = np.asarray(latents)
        if a.ndim != 2 or not a.size or len(ids) != len(a) or len(set(ids)) != len(ids):
            raise ValueError('unique IDs and one vector per ID required')
        self.reserved_bytes = _reserve(policy, *a.shape, batch_limit, output_slots, ceiling_bytes)
        self.ids = ids
        self._latents = np.array(a, dtype=np.float32, copy=True, order='C')
        self._latents.setflags(write=False)
        self._batch = batch_limit
        self._render = render_fn or partial(render_batch, device=self.device)
        self._out = deque()
        self._slots = output_slots
        self._cv = threading.Condition()
        self._ready = 0 if staged else len(ids)
        self._cancel = self._done = False
        self._partial = []
        self._error = None
        self.max_backlog = 0
        self._thread = threading.Thread(target=self._run, name='fixture-render', daemon=True)
        self._thread.start()

    def publish(self, segment_id):
        """Release the next preadmitted snapshot alongside its text, never wait on I/O."""
        with self._cv:
            if self._cancel or self._done or self.ids[self._ready:self._ready+1] != (segment_id,):
                raise ValueError('inactive or out-of-order publication')
            self._ready += 1
            self._cv.notify_all()

    def _run(self):
        try:
            for start in range(0, len(self.ids), self._batch):
                end = min(start + self._batch, len(self.ids))
                with self._cv:
                    self._cv.wait_for(lambda: self._cancel or self._ready >= end)
                    if self._cancel:
                        return
                batch = self._latents[start:end]
                tiles = np.asarray(self._render(batch))
                if tiles.dtype != np.uint8 or tiles.shape != batch.shape:
                    raise ValueError('renderer output exceeds reserved tile contract')
                for i in range(start, end):
                    with self._cv:
                        self._cv.wait_for(lambda: self._cancel or len(self._out) < self._slots)
                        if self._cancel:
                            return
                        self._out.append((self.ids[i], tiles[i-start].tobytes()))
                        self.max_backlog = max(self.max_backlog, len(self._out))
                        self._cv.notify_all()
                del tiles
        except BaseException as exc:
            self._error = exc
        finally:
            with self._cv:
                self._done = True
                self._cv.notify_all()

    def receive(self, timeout=None):
        """Single consumer: (id, immutable grayscale bytes), or None at EOF."""
        with self._cv:
            if not self._cv.wait_for(lambda: self._cancel or self._done or self._out, timeout):
                raise TimeoutError('visual flush timed out')
            if self._cancel:
                raise RuntimeError('stream cancelled')
            if self._out:
                self._cv.notify_all()
                return self._out.popleft()
            if self._error:
                raise self._error
            return None

    def drain(self, timeout=None):
        """Digest consumer. A timed-out flush can resume without losing its prefix."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            item = self.receive(None if deadline is None else max(0, deadline - time.monotonic()))
            if item is None:
                self._thread.join()
                result, self._partial = self._partial, []
                return result
            key, pixels = item
            self._partial.append((key, tile_digest(np.frombuffer(pixels, np.uint8))))

    def cancel(self, timeout=1):
        with self._cv:
            self._cancel = True
            self._out.clear()
            self._cv.notify_all()
        self._thread.join(timeout)
        return not self._thread.is_alive()


def verify(ids, latents, actual):
    expected = [(i, tile_digest(render(z))) for i, z in zip(ids, latents, strict=True)]
    return {'ordered_coverage': actual == expected, 'expected_count': len(expected),
            'actual_count': len(actual), 'expected': expected, 'actual': actual}


def emit_blocks(cell, latents, write, stream=None):
    """One write and one decision per block, even for a burst or a partial batch."""
    for i, z in enumerate(latents):
        if i and cell.traffic == 'steady':
            time.sleep(.0001)
        decision = int(np.argmax(z))
        text = ' '.join(f'{i * cell.block + j}:{decision}' for j in range(cell.block))
        write((i, text, decision))
        if stream is not None:
            stream.publish(i)


def _trial(cell, latents, mode, device, ceiling, slots, consumer):
    gate = threading.Event()
    entered = threading.Event()

    def draw(batch):
        if mode == 'blocked':
            entered.set()
            if not gate.wait(30):
                raise TimeoutError('producer stalled')
        if mode == 'slow':
            time.sleep(.001)
        return render_batch(batch, device)

    stream = None
    transcript = []
    start = time.perf_counter()
    try:
        if mode != 'off':
            stream = FixtureStream(range(len(latents)), latents, batch_limit=cell.batch,
                                   ceiling_bytes=ceiling, output_slots=slots, staged=True,
                                   device=device, render_fn=draw)
            pending = consumer.submit(stream.drain, 60)
        emit_blocks(cell, latents, transcript.append, stream)
        end = time.perf_counter()
        if mode == 'blocked' and not entered.wait(5):
            raise TimeoutError('renderer did not reach closed gate')
        gate.set()
        actual = pending.result() if stream else []
        return (transcript, actual, end - start, time.perf_counter() - end,
                stream.max_backlog if stream else 0, stream.reserved_bytes if stream else 0)
    finally:
        gate.set()
        if stream is not None and not stream._done:
            stream.cancel()


def measure(cell, count=16, repeats=3, ceiling_bytes=None, *, default_device=False, seconds=0):
    if count < 1 or repeats < 1 or not 0 <= seconds < float('inf'):
        raise ValueError('positive count/repeats and finite nonnegative duration required')
    cpu_start = time.process_time()
    start = time.perf_counter()
    device = jax.devices()[0] if default_device else jax.devices('cpu')[0]
    policy = POLICIES.get(device.platform)
    if not policy or cell.batch > policy.batch:
        raise StreamRejected('unsupported backend or batch')
    slots = min(cell.batch, count, policy.slots)
    _reserve(policy, count, cell.width, cell.batch, slots, ceiling_bytes)
    latents = fixture(cell, count, device=device)
    cold = time.perf_counter() - start
    expected = [(i, tile_digest(render(z))) for i, z in enumerate(latents)]
    modes = list(dict.fromkeys(('off', cell.renderer, 'blocked')))
    samples = {m: [] for m in modes}
    warm = {}
    reference = None
    with ThreadPoolExecutor(max_workers=1) as consumer:
        def checked(mode):
            nonlocal reference
            text, actual, elapsed, drain, peak, reserved = _trial(
                cell, latents, mode, device, ceiling_bytes, slots, consumer)
            if reference is None:
                reference = text
            if len(text) != count or text != reference:
                raise RuntimeError(f'{mode}: text or decision mismatch')
            if mode != 'off' and actual != expected:
                raise RuntimeError(f'{mode}: tile order, coverage or content mismatch')
            return elapsed, drain, peak, reserved

        for mode in modes:
            elapsed, drain, _, _ = checked(mode)
            warm[mode] = elapsed + drain
        measured = time.perf_counter()
        n = 0
        while n < repeats or time.perf_counter() - measured < seconds:
            shift = n % len(modes)
            for mode in modes[shift:] + modes[:shift]:
                samples[mode].append(checked(mode))
            n += 1
    duration = time.perf_counter() - measured
    measurements = {}
    for mode, rows in samples.items():
        times, drains, peaks, reservations = zip(*rows, strict=True)
        measurements[mode] = {
            'text_p50_s': float(np.percentile(times, 50)),
            'text_p95_s': float(np.percentile(times, 95)),
            'segments_per_s': count * n / sum(times), 'drain_s': sum(drains) / n,
            'max_output_backlog': max(peaks), 'peak_occupancy': max(peaks) / slots,
            'reserved_bytes': max(reservations), 'identical_text_decisions': True,
            'all_repeats_coverage': True if mode != 'off' else None}
    stats = device.memory_stats() or {}
    return {'cell': asdict(cell), 'backend': device.platform, 'device': str(device),
            'device_kind': device.device_kind, 'policy': asdict(policy), 'output_slots': slots,
            'count': count, 'repeats': n, 'measured_s': duration, 'cold_fixture_s': cold,
            'first_trial_s': warm, 'measurements': measurements, 'ordered_tiles': expected,
            'transcript_sha256': hashlib.sha256(json.dumps(reference).encode()).hexdigest(),
            'process_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'device_peak_bytes_in_use': stats.get('peak_bytes_in_use'),
            'cpu_s': time.process_time() - cpu_start}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--indices', default='0,1,2')
    parser.add_argument('--count', type=int, default=16)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--seconds', type=float, default=0, help='minimum measured seconds per cell')
    parser.add_argument('--default-device', action='store_true', help='use JAX default instead of CPU')
    parser.add_argument('--ceiling-bytes', type=int)
    args = parser.parse_args()
    grid = cell_grid()
    indices = [int(i) for i in args.indices.split(',')]
    if len(set(indices)) != len(indices) or not all(0 <= i < len(grid) for i in indices):
        parser.error('indices must be distinct and in the grid')
    receipt = {'version': 'FB-2', 'jax': jax.__version__, 'numpy': np.__version__,
               'grid_size': len(grid), 'missing': indices.copy(), 'cells': [],
               'requested_ceiling_bytes': args.ceiling_bytes, 'default_device': args.default_device,
               'limitations': 'Synthetic preadmitted blocks; fp32 renderer; text percentiles per response including admission; process/device peaks cumulative; payload cap excludes runtime, metadata and scratch; first trials may reuse JIT caches.'}
    output = Path(args.output)
    if output.exists():
        parser.error('use a fresh shard output')
    tmp = output.with_name(output.name + '.tmp')
    for index in indices:
        try:
            row = measure(grid[index], args.count, args.repeats, args.ceiling_bytes,
                          default_device=args.default_device, seconds=args.seconds)
            receipt['cells'].append({'index': index, **row})
            receipt['missing'].remove(index)
        except Exception as exc:
            receipt['error'] = str(exc)
            raise
        finally:
            tmp.write_text(json.dumps(receipt, indent=2) + '\n')
            tmp.replace(output)


if __name__ == '__main__':
    main()
