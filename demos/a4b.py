"""A4V | A4b | build: digest-bound, host-narrated replay with real FIFO tiles.

No fitting. The fixture is planted, not a trained or joint predictive model.
See demos/a4b.md for the versioned artifact adapter and its limits.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import threading
from time import perf_counter

import numpy as np

from jepa_play import a4b_caller as caller, a4b_policy as policy
from jepa_play.a4b_scoring import score
from jepa_play.expression import LatentVisualRenderer
from jepa_play.expression_live import ExpressionStream


VERSION = 'A4V-1'


def digest(data):
    return sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2) + '\n').encode()


def bundle_header(path, expected=None):
    path = Path(path).resolve()
    raw = path.read_bytes()
    pin = expected or path.with_suffix(path.suffix + '.sha256').read_text().strip()
    if len(pin) != 64 or digest(raw) != pin:
        raise ValueError('bundle digest mismatch')
    return json.loads(raw), pin


def load_bundle(path, expected=None):
    """Verify ALL files before parsing arrays. Load exactly the verified bytes."""
    path = Path(path).resolve()
    bundle, pin = bundle_header(path, expected)
    if bundle['version'] != VERSION or set(bundle['artifacts']) != {'manifest', 'panel', 'checkpoint'}:
        raise ValueError('unsupported bundle adapter')
    blobs, pins = {}, {path: pin}
    for role, entry in bundle['artifacts'].items():
        target = (path.parent / entry['path']).resolve()
        if not target.is_relative_to(path.parent):
            raise ValueError('artifact outside bundle directory')
        data = target.read_bytes()
        if digest(data) != entry['sha256']:
            raise ValueError(role + ' digest mismatch')
        blobs[role] = data
        pins[target] = entry['sha256']
    manifest = json.loads(blobs['manifest'])
    if manifest['version'] != VERSION:
        raise ValueError('unsupported manifest')
    with np.load(BytesIO(blobs['panel']), allow_pickle=False) as panel:
        if set(panel.files) != {'scores', 'truth'}:
            raise ValueError('unexpected panel fields')
        scores, truth = panel['scores'], panel['truth']
    caller.display(scores)
    caller.check_slots(truth, len(scores))
    histories = manifest['histories']
    if (len(histories) != len(scores) or [x['row'] for x in histories] != list(range(len(scores)))
            or len({(x['task'], x['history']) for x in histories}) != len(histories)
            or any(x['task'] not in ('register', 'route') or type(x['length']) is not int
                   for x in histories)):
        raise ValueError('invalid ordered history manifest')
    arms = manifest['arms']
    seeds = manifest['seeds']
    if (not arms or len(set(arms)) != len(arms) or not set(arms) <= set(policy.ARMS + caller.SCRIPTS)
            or not seeds or not set(seeds) <= set(policy.SEEDS) or len(set(seeds)) != len(seeds)):
        raise ValueError('invalid arm/seed matrix')
    weights = {}
    with np.load(BytesIO(blobs['checkpoint']), allow_pickle=False) as checkpoint:
        expected_keys = {f'{seed}_{arm}_{i}' for seed in seeds for arm in arms
                         if arm in policy.ARMS for i in range(4)}
        if set(checkpoint.files) != expected_keys:
            raise ValueError('checkpoint matrix mismatch')
        shapes = ((18 + 4 * policy.H, 3 * policy.H), (3 * policy.H,), (policy.H, 5), (5,))
        for seed in seeds:
            for arm in arms:
                if arm in policy.ARMS:
                    leaves = tuple(checkpoint[f'{seed}_{arm}_{i}'] for i in range(4))
                    if any(x.dtype != np.float32 or x.shape != shape or not np.isfinite(x).all()
                           for x, shape in zip(leaves, shapes, strict=True)):
                        raise ValueError('invalid checkpoint leaves')
                    weights[seed, arm] = leaves
    return dict(bundle=bundle, manifest=manifest, scores=scores, truth=truth,
                weights=weights, pins=pins, digest=pin, path=str(path))


def verify_unchanged(loaded):
    for path, pin in loaded['pins'].items():
        if digest(path.read_bytes()) != pin:
            raise ValueError('artifact changed during replay: ' + path.name)


def make_fixture(directory):
    """Small planted readouts, five synthetic truth strata per adapter task."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    truth = np.array([[[1, 2, 3, 4], [1, 7, 3, 0]],
                      [[1, 2, 3, 4], [6, 7, 3, 0]],
                      [[1, 2, 3, 4], [6, 2, 7, 0]],
                      [[1, 2, 3, 4], [6, 2, 3, 0]],
                      [[1, 2, 3, 4], [6, 2, 3, 4]]], np.uint8)
    truth = np.concatenate((truth, truth))
    np.savez(directory / 'panel.npz', scores=np.eye(8, dtype=np.float32)[truth], truth=truth)
    # Small random recurrence with a planted readout: no training or capability claim.
    rng = np.random.default_rng(41)
    leaves = [rng.normal(0, .03, shape).astype(np.float32) for shape in
              ((18 + 4 * policy.H, 3 * policy.H), (3 * policy.H,), (policy.H, 5), (5,))]
    weights = {}
    for arm, menu in zip(policy.ARMS, (1, 4, 2, 4), strict=True):
        bias = np.zeros(5, np.float32)
        bias[4] = 1.
        bias[menu] = 10.
        for i, leaf in enumerate((*leaves[:-1], bias)):
            weights[f'41_{arm}_{i}'] = leaf
    np.savez(directory / 'checkpoint.npz', **weights)
    manifest = dict(version=VERSION, synthetic=True, seeds=[41],
                    arms=list(policy.ARMS + caller.SCRIPTS),
                    histories=[dict(row=i, task=task, history=f'fixture-{i % 5}', length=7)
                               for i, task in enumerate(['register'] * 5 + ['route'] * 5)])
    (directory / 'manifest.json').write_bytes(json_bytes(manifest))
    bundle = dict(version=VERSION, provenance='planted synthetic fixture; no real fit; route is not transfer',
                  artifacts={role: dict(path=name, sha256=digest((directory / name).read_bytes()))
                             for role, name in [('manifest', 'manifest.json'), ('panel', 'panel.npz'),
                                                ('checkpoint', 'checkpoint.npz')]})
    raw = json_bytes(bundle)
    path = directory / 'bundle.json'
    path.write_bytes(raw)
    path.with_suffix('.json.sha256').write_text(digest(raw) + '\n')
    return path


def select_histories(loaded, tasks):
    """First in manifest order per task/length/truth stratum, common first."""
    truth = loaded['truth']
    gap = truth[:, 0] != truth[:, 1]
    strata = np.where(gap[:, 0], np.argmax(np.c_[gap[:, 1:], np.ones(len(gap), bool)], 1) + 1, 0)
    first = {}
    for h, stratum in zip(loaded['manifest']['histories'], strata, strict=True):
        if h['task'] in tasks:
            first.setdefault((h['task'], h['length'], int(stratum)), h)
    if any(not any(k[0] == task for k in first) for task in tasks):
        raise ValueError('requested task absent from bundle')
    return [first[k] for task in tasks for k in sorted(first) if k[0] == task]


def run_replay(loaded, output, *, seed=41, tasks=('register', 'route'), arms=None,
               retrieval=('off', 'on'), modes=caller.MODES, worlds=(0, 1), delays=(0, 3),
               renderer='on', write=None):
    """Text is emitted inside caller hooks; the gate opens only AFTER text completion.

    Observer/text callbacks must themselves be nonblocking. Rendering never runs
    in the caller thread. Latencies are cumulative wall seconds from run start,
    including compilation; no warm inference performance claim.
    """
    verify_unchanged(loaded)
    if seed not in loaded['manifest']['seeds']:
        raise ValueError('seed absent from bundle')
    arms = tuple(loaded['manifest']['arms']) if arms is None else tuple(arms)
    if not arms or not set(arms) <= set(loaded['manifest']['arms']):
        raise ValueError('arm absent from bundle')
    if renderer not in ('off', 'on', 'blocked'):
        raise ValueError('invalid renderer')
    modes = tuple(m for availability in retrieval for m in modes
                  if ('off' if m == 'off' else 'on') == availability)
    if not modes:
        raise ValueError('no compatible modes')
    histories = select_histories(loaded, tasks)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    gate, entered = threading.Event(), threading.Event()
    renderers = {}

    def draw(z):
        if renderer == 'blocked':
            entered.set()
            if not gate.wait(120):
                raise TimeoutError('text did not complete before rendering timeout')
        size = z.size
        if size not in renderers:
            renderers[size] = LatentVisualRenderer(size)
        return renderers[size].render(z)

    stream = ExpressionStream(draw) if renderer != 'off' else None
    blocks, decisions, times = [], [], []
    counts = defaultdict(int)
    query_started, response_times = {}, []
    query = 0
    started = perf_counter()
    with (output / 'text.jsonl').open('x') as text_file:
        def emit(q, key, stage, text, latent):
            segment = counts[q]
            counts[q] += 1
            row = dict(query_id=q, segment_index=segment, key=key, stage=stage, text=text,
                       latent_sha256=digest(np.asarray(latent, np.float32).tobytes()))
            blocks.append(row)
            text_file.write(json.dumps(row) + '\n')
            text_file.flush()
            if write is not None:
                write(row)
            times.append(perf_counter() - started)
            if stage == 'forecast':
                query_started[q] = perf_counter()
            elif stage == 'evaluation':
                response_times.append(perf_counter() - query_started[q])
            if stream is not None:
                stream.submit(q, segment, np.asarray(latent).reshape(-1))

        try:
            for h in histories:
                row = h['row']
                scores, truth = loaded['scores'][row:row+1], loaded['truth'][row:row+1]
                for arm in arms:
                    for mode in modes:
                        for delay in delays:
                            queries, keys, last = {}, {}, {}
                            for w in worlds:
                                queries[w] = query
                                keys[w] = dict(bundle=loaded['digest'], task=h['task'], history=h['history'],
                                               length=h['length'], arm=arm, seed=seed, mode=mode,
                                               world=w, delay=delay)
                                emit(query, keys[w], 'forecast', f'candidate forecasts {scores[0].argmax(-1).tolist()}', scores[0])
                                query += 1
                            active = []

                            def on_event(stage, latent, values):
                                nonlocal active
                                if stage == 'opening':
                                    active = [w for w in range(2) if 8 <= values[0, w] <= 10 and mode != 'off']
                                    entries = [(w, latent[0, w], int(values[0, w])) for w in worlds]
                                else:
                                    entries = [(w, latent[i], values[i]) for i, w in enumerate(active) if w in worlds]
                                for w, z, value in entries:
                                    if stage == 'report':
                                        offset, reply = map(int, value)
                                        text = f'probe {offset}; bill {offset}; reply {reply}'
                                    else:
                                        action = int(value)
                                        refuse = action == (11 if stage == 'opening' else 8)
                                        text = f'{stage}: ' + ('refuse' if refuse else
                                               f'commit {action}' if 0 <= action < 8 else
                                               f'probe {action - 7}' if stage == 'opening' and 8 <= action <= 10 else 'invalid')
                                    last[w] = z
                                    emit(queries[w], keys[w], stage, text, z)

                            trace = caller.replay(scores, truth, mode, arm,
                                                  params=loaded['weights'].get((seed, arm)), delay=delay,
                                                  oracle_slots=truth if arm == 'oracle' else None, on_event=on_event)
                            result = score(trace, truth)
                            for w in worlds:
                                d = dict(key=keys[w], opening=int(trace.opening[0, w]), probe=int(trace.probe[0, w]),
                                         reply=int(trace.reply[0, w]), final=int(trace.final[0, w]),
                                         answer=int(trace.answer[0, w]), credits=int(trace.bill.credits[0, w]),
                                         supported=bool(result.episodes['supported_correct'][0, w]),
                                         truth=int(truth[0, w, 0]), prefix_hash=trace.prefix_hash)
                                decisions.append(d)
                                emit(queries[w], keys[w], 'evaluation',
                                     f'answer {d["answer"]}; truth {d["truth"]}; supported {d["supported"]}; credits {d["credits"]}', last[w])
            text_done = perf_counter() - started
            blocked_before_release = None
            if renderer == 'blocked':
                if not entered.wait(5):
                    raise TimeoutError('renderer did not enter gate')
                blocked_before_release = len(stream.results()) == 0 and not gate.is_set()
                if not blocked_before_release:
                    raise RuntimeError('renderer was not blocked through text completion')
        finally:
            gate.set()
            if stream is not None:
                tiles = stream.close()
            else:
                tiles = []
    verify_unchanged(loaded)
    expected = [(b['query_id'], b['segment_index']) for b in blocks]
    actual = [(t.query_id, t.segment_index) for t in tiles]
    if stream is not None and actual != expected:
        raise RuntimeError('tile coverage/order mismatch')
    with (output / 'tiles.jsonl').open('x') as sink:
        for tile, block in zip(tiles, blocks):
            sink.write(json.dumps(dict(query_id=tile.query_id, segment_index=tile.segment_index,
                                       key=block['key'], digest=tile.digest, rgb=tile.rgb.tolist())) + '\n')
    (output / 'decisions.json').write_bytes(json_bytes(decisions))
    receipt = dict(version=VERSION, bundle_sha256=loaded['digest'], bundle=loaded['path'],
                   synthetic=loaded['manifest'].get('synthetic', False), renderer=renderer,
                   blocks=len(blocks), tiles=len(tiles), ordered_coverage=actual == expected if stream else None,
                   all_text_before_unblock=blocked_before_release, text_first_s=times[0], text_last_s=times[-1],
                   text_p50_s=float(np.percentile(times, 50)), text_p95_s=float(np.percentile(times, 95)),
                   response_p50_s=float(np.percentile(response_times, 50)),
                   response_p95_s=float(np.percentile(response_times, 95)),
                   text_done_before_drain_s=text_done, total_s=perf_counter() - started,
                   latency_definition='text_*: cumulative block emission wall seconds; response_*: forecast-to-evaluation per episode; includes JIT, excludes drain',
                   transcript_sha256=digest(json_bytes(blocks)), decisions_sha256=digest(json_bytes(decisions)),
                   tile_digest_sha256=digest(json_bytes([(t.query_id, t.segment_index, t.digest) for t in tiles])),
                   sink=str((output / 'tiles.jsonl').resolve()), episodes=len(decisions),
                   artifacts_unchanged=True, histories=[h['row'] for h in histories],
                   limits='host narration; frozen displays, not joint forward; synthetic route is not transfer; no capability gate or first-failure mining')
    (output / 'receipt.json').write_bytes(json_bytes(receipt))
    return receipt


def csv_choice(value, choices):
    values = tuple(value.split(','))
    if not values or len(set(values)) != len(values) or not set(values) <= set(choices):
        raise argparse.ArgumentTypeError('choose comma-separated values from ' + ','.join(choices))
    return values


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    fixture = commands.add_parser('fixture', help='write planted synthetic bundle, never fit')
    fixture.add_argument('--output', type=Path, required=True)
    joint = commands.add_parser('joint-fixture', help='plant train-only JXV-1 inputs, never fit')
    joint.add_argument('--output', type=Path, required=True)
    replay = commands.add_parser('replay', help='replay A4V-1 or JXV-1 artifacts',
                                 description='JXV-1: seed 41, both tasks/worlds/delays, all modes and arms; '
                                 'automatically compares off/on/blocked renderers. Held requires cohort admission.')
    replay.add_argument('--bundle', type=Path, required=True)
    replay.add_argument('--bundle-sha256', help='external bundle pin; otherwise read bundle.json.sha256')
    replay.add_argument('--output', type=Path, default=Path('a4b-replay'))
    replay.add_argument('--seed', type=int, default=41)
    replay.add_argument('--task', type=lambda v: csv_choice(v, ('register', 'route')), default=('register', 'route'))
    replay.add_argument('--retrieval', type=lambda v: csv_choice(v, ('off', 'on')), default=('off', 'on'))
    replay.add_argument('--modes', type=lambda v: caller.MODES if v == 'all' else csv_choice(v, caller.MODES), default=caller.MODES)
    replay.add_argument('--arms', type=lambda v: csv_choice(v, policy.ARMS + caller.SCRIPTS))
    replay.add_argument('--worlds', choices=('both', 'A', 'B'), default='both')
    replay.add_argument('--delays', type=lambda v: tuple(map(int, csv_choice(v, ('0', '3')))), default=(0, 3))
    replay.add_argument('--cases', choices=('first-per-stratum',), default='first-per-stratum')
    replay.add_argument('--renderer', choices=('off', 'on', 'blocked'), help='A4V-1 only; default on')
    args = parser.parse_args(argv)
    try:
        if args.command == 'fixture':
            print(make_fixture(args.output).resolve())
        elif args.command == 'joint-fixture':
            from demos.jx_replay import make_fixture as plant
            print(plant(args.output).resolve())
        else:
            bundle, pin = bundle_header(args.bundle, args.bundle_sha256)
            if bundle['version'] == 'JXV-1':
                from demos.jx_replay import replay_joint
                command = sys.orig_argv if argv is None else [sys.executable, '-m', 'demos.a4b', *argv]
                replay_joint(args, bundle, pin, command)
                return
            loaded = load_bundle(args.bundle, pin)
            receipt = run_replay(loaded, args.output, seed=args.seed, tasks=args.task, arms=args.arms,
                                 retrieval=args.retrieval, modes=args.modes,
                                 worlds=(0, 1) if args.worlds == 'both' else (0,) if args.worlds == 'A' else (1,),
                                 delays=args.delays, renderer=args.renderer or 'on')
            print(json.dumps(receipt, sort_keys=True))
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f'a4b: {exc}\n')


if __name__ == '__main__':
    main()
