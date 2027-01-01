"""MV2: warmed CPU replay measurements; fixtures are not capability scores."""
import argparse
import hashlib
import json
import os
import platform
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from jepa_play.expression import LatentVisualRenderer, tile_digest
from jepa_play.expression_live import ExpressionStream

MODES = ('off', 'normal', 'slow', 'blocked')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def check(reference, text, decisions, expected, actual, mode):
    if (text, decisions) != reference:
        raise ValueError(f'{mode}: text or decisions differ from off')
    if mode != 'off' and actual != expected:
        raise ValueError(f'{mode}: dropped or reordered tiles or changed content')


def trial(path, mode, state):
    from demos import register_v0, a4b
    from experiments import a3_replay
    from jepa_play import a3_models

    release, entered = threading.Event(), threading.Event()
    renders = {}
    snapshots = []

    def expected_tiles():
        # Recompute after the replay, independently of the worker output.
        oracles = {}
        result = []
        for q, i, z in snapshots:
            if z.size not in oracles:
                oracles[z.size] = LatentVisualRenderer(z.size)
            result.append((q, i, tile_digest(oracles[z.size].render(z))))
        return result
    def draw(z):
        if mode == 'blocked':
            entered.set()
            if not release.wait(120):
                raise TimeoutError('blocked renderer timed out')
        if mode == 'slow':
            time.sleep(.001)
        z = np.asarray(z).reshape(-1)
        if z.size not in renders:
            renders[z.size] = LatentVisualRenderer(z.size)
        return renders[z.size].render(z)

    text, times = [], []
    peak = 0
    stream = None
    t0 = time.perf_counter()
    def write(line):
        nonlocal peak
        text.append(line)
        times.append(time.perf_counter() - t0)
        if stream is not None:
            peak = max(peak, stream.pending_count)

    if path == 'a4':
        # The real replay owns its stream, stall gate and persistent outputs.
        # Its scratch raw tiles are removed by TemporaryDirectory on return.
        original = a4b.ExpressionStream
        instances = []
        class Instrumented(original):
            def __init__(self, render, **kwargs):
                def wrapped(z):
                    if mode == 'slow':
                        time.sleep(.001)
                    return render(z)
                super().__init__(wrapped, **kwargs)
                instances.append(self)
                self.peak = 0
            def submit(self, *args):
                snapshots.append((int(args[0]), int(args[1]), np.array(args[2], dtype=np.float32, copy=True).reshape(-1)))
                super().submit(*args)
                self.peak = max(self.peak, self.pending_count)
        a4b.ExpressionStream = Instrumented
        try:
            with tempfile.TemporaryDirectory(prefix='mv2-a4-') as tmp:
                def emit(row):
                    write([row['query_id'], row['segment_index'], row['text']])
                result = a4b.run_replay(state, Path(tmp) / 'replay', tasks=('register',),
                                        arms=('P',), retrieval=('off',),
                                        worlds=(0,), delays=(0,),
                                        renderer='on' if mode in ('normal', 'slow') else mode,
                                        write=emit)
                decisions = json.loads((Path(tmp) / 'replay' / 'decisions.json').read_text())
                expected_ids = [(x[0], x[1]) for x in text]
                expected = expected_tiles() if mode != 'off' else []
                if mode != 'off' and [x[:2] for x in expected] != expected_ids:
                    raise ValueError('A4 missing submitted latent')
                actual = [(r['query_id'], r['segment_index'], r['digest']) for r in
                          map(json.loads, (Path(tmp) / 'replay' / 'tiles.jsonl').read_text().splitlines())]
                end = time.perf_counter()
                return dict(text=text, decisions=decisions, expected=expected, actual=actual,
                            first=times[0], final=times[-1], drain=result['total_s'] - result['text_done_before_drain_s'],
                            peak=instances[0].peak if instances else 0,
                            blocked=result['all_text_before_unblock'], elapsed=end-t0)
        finally:
            a4b.ExpressionStream = original

    if mode != 'off':
        class TrackingStream(ExpressionStream):
            def submit(self, q, i, z):
                snapshots.append((int(q), int(i), np.array(z, dtype=np.float32, copy=True).reshape(-1)))
                super().submit(q, i, z)
        stream = TrackingStream(draw, keep_tiles=False)
    try:
        if path == 'register':
            memory = state()
            register_v0.emit(0, register_v0.revise(memory, 0, 1, 4), stream, write)
        elif path == 'a3':
            family = dict(id=0, length=5, edit=2,
                          words=[[[a, 2, b, 4, 5] for a in range(2)] for b in (3, 6)],
                          cases=[dict(starts=[x, x], ends=[[2, 4], [4, 2]]) for x in range(2)])
            a3_replay.emit(0, a3_replay.blocks('graph', family, a3_models.init(31), 'a'*64, True), stream, write)
        else:
            raise ValueError(path)
        if mode == 'blocked' and (not entered.wait(5) or stream.results()):
            raise RuntimeError('renderer did not stay blocked through text')
    finally:
        release.set()
    drain_start = time.perf_counter()
    tiles = stream.close() if stream else []
    drain = time.perf_counter() - drain_start
    expected = expected_tiles() if stream else []
    if stream and [x[:2] for x in expected] != [(0, i) for i in range(len(text))]:
        raise ValueError('missing submitted latent')
    actual = [(x.query_id, x.segment_index, x.digest) for x in tiles]
    # These replay texts contain the decisions; preserve a separate hash explicitly.
    return dict(text=text, decisions=text, expected=expected, actual=actual,
                first=times[0], final=times[-1], drain=drain, peak=peak,
                blocked=True if mode == 'blocked' else None, elapsed=time.perf_counter()-t0)


def measure(path, repeats=5, main=None):
    if main is None:
        main = os.environ.get('JEPA_PLAY_MAIN', Path(__file__).resolve().parents[1])
    from demos import a4b
    from experiments.register_v0 import LABELS, Memory, load_fit
    if repeats < 1:
        raise ValueError('repeats must be positive')
    start = time.perf_counter()
    if path == 'register':
        fit = load_fit(Path(main) / '.data/ro02-project/j1636-register-return-20261230-195753/fit/11-forecast.npz')
        ops = tuple(LABELS.index(op) for op in '+3 +2 right 7-x 3x+1 +1 +1 +2'.split())
        state = lambda: Memory.begin(fit, ops)
    elif path == 'a4':
        # Owned by this invocation and deleted after measurement.
        temp = tempfile.TemporaryDirectory(prefix='mv2-fixture-')
        state = a4b.load_bundle(a4b.make_fixture(Path(temp.name) / 'bundle'))
    else:
        state = None
    cold_setup = time.perf_counter() - start
    warm = {m: trial(path, m, state) for m in MODES}
    ref = (warm['off']['text'], warm['off']['decisions'])
    for mode, row in warm.items():
        check(ref, row['text'], row['decisions'], row['expected'], row['actual'], mode)
    samples = {m: [] for m in MODES}
    order = []
    for i in range(repeats):
        for mode in MODES[i % 4:] + MODES[:i % 4]:
            row = trial(path, mode, state)
            check(ref, row['text'], row['decisions'], row['expected'], row['actual'], mode)
            samples[mode].append(row)
            order.append(mode)
    cells = {}
    for mode, rows in samples.items():
        p = lambda key, n: float(np.percentile([r[key] for r in rows], n))
        count = len(rows[0]['text'])
        cells[mode] = dict(blocks=count, first_p50_s=p('first', 50), first_p95_s=p('first', 95),
                           final_p50_s=p('final', 50), final_p95_s=p('final', 95),
                           segments_per_s=count * repeats / sum(r['final'] for r in rows),
                           backlog_max=max(r['peak'] for r in rows), drain_p50_s=p('drain', 50),
                           ordered_coverage=None if mode == 'off' else 1.0,
                           text_sha256=digest(rows[0]['text']), decisions_sha256=digest(rows[0]['decisions']),
                           blocked_through_text=all(r['blocked'] for r in rows) if mode == 'blocked' else None)
    if path == 'a4':
        temp.cleanup()
    return dict(version='MV2-provisional', path=path, repeats=repeats, setup_s=cold_setup,
                cold_trial_s={m: r['elapsed'] for m, r in warm.items()}, order=order, cells=cells,
                platform=platform.platform(), cpu_count=os.cpu_count(), load=os.getloadavg(),
                limitations='Host-authored narration; planted A3/A4 fixtures; off has no visual coverage. First/final are cumulative from trial start, include setup and A4 scratch I/O; backlog sampled after submit, excludes in-flight render. Register/A3 decisions are embedded in text. A4 transiently writes raw tiles in TMPDIR then deletes them.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('path', choices=('register', 'a4', 'a3'))
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = measure(args.path, args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as out:
        json.dump(result, out, indent=2)
        out.write('\n')


if __name__ == '__main__':
    main()
