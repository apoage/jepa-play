"""JXV-3 | A4b | build | Can a frozen JXE decision be replayed with FIFO expression?

Planted inputs are regenerated, never resolved from panel paths. Held inputs
have exactly one entrance: the production JXE admission and panel loaders.
"""
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
import shlex
from threading import Event
from time import perf_counter_ns

import jax
import numpy as np

from experiments import jx_data, jx_run as run
from jepa_play import jx_gate, jx_model as model, jx_truth, jx_worlds as worlds
from jepa_play.expression import ExpressionStream
from jepa_play.readiness import digest, identity, read, require
from jepa_play.response import emit_response_segment

FIT = '31-41-J+P'
STRATA = ('common', '1', '2', '3', 'none')
SEED = 814
GATE = run.ROOT / jx_gate.GATE


def plant(task, length):
    """Keep the first qualifying family adding each new truth stratum, not model hits."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    families, seen, found = [], set(), set()
    for attempt, (words, arms, pos) in enumerate(worlds.proposals(rng, task, length)):
        if worlds.rejection(words, arms, set(), seen):
            continue
        colors = worlds.candidates(words, arms)
        graphs = [worlds.graph(arms, w) for w in words] if arms else None
        _, rows, _ = jx_truth.enumerate_family(task, length, len(families), colors, graphs)
        strata = {row['stratum'] for row in rows}
        if strata - found:
            found.update(strata)
            seen.update(worlds.keys(colors))
            families.append((dict(ordinal=len(families), attempt=attempt, edit=pos), colors, graphs))
        if found == set(STRATA) and len(families) >= 2:
            return jx_data.panel(task, length, families)[0]
    raise ValueError('incomplete fixture strata')


def planted(cfg):
    panels, pins = {}, {}
    for task, length in product(cfg['tasks'], cfg['lengths']):
        files = plant(task, length)
        pins[f'train/{task}/{length}'] = {k: sha256(v).hexdigest() for k, v in files.items()}
        panels[task, length] = (np.load(BytesIO(files['colors.npy']), allow_pickle=False),
                                json.loads(files['histories.json']),
                                np.load(BytesIO(files['service.npy']), allow_pickle=False))
    return dict(schema='JXV-train-1', seed=SEED, panels=pins), panels


def make_fixture(directory):
    directory.mkdir(parents=True, exist_ok=False)
    manifest, _ = planted(run.protocol())
    path = directory / 'train.json'
    path.write_text(json.dumps(manifest, sort_keys=True))
    tree = model.initialize(31)
    # Exercise service, missing and disconnected attempts, not learned skill.
    tree['policy'] = (*tree['policy'][:-1], np.array([0., 10., 0., 0., 5.], np.float32))
    checkpoint = model.save_checkpoint(directory / 'fixture.jxm', tree, 31, 41, 'J+P', digest(path))
    bundle = dict(version='JXV-1', kind='fixture', manifest_sha256=digest(path),
                  checkpoint_sha256=checkpoint, gate_sha256=digest(GATE))
    path = directory / 'bundle.json'
    path.write_text(json.dumps(bundle, sort_keys=True))
    path.with_suffix('.json.sha256').write_text(digest(path)+'\n')
    return path


def inputs(path, bundle, pin):
    require(digest(path) == pin, 'bundle digest mismatch')
    root = path.resolve().parent
    if bundle['kind'] == 'held':
        try:
            fits, data = root / bundle['fits'], root / bundle['worlds']
            frozen, manifest, trees, hashes = run.admit(fits, data, bundle['cohort_id'])
            require(frozen['sources'][jx_gate.GATE] == bundle['gate_sha256'] and
                    frozen['worlds'] == bundle['manifest_sha256'] and
                    hashes[FIT] == bundle['checkpoint_sha256'], 'bundle identity')
        except (OSError, KeyError, ValueError, TypeError, IndexError, RuntimeError) as exc:
            raise ValueError('held door: cohort not admitted') from exc
        return frozen['config'], trees[FIT], run.panels(data, manifest, frozen['config'])

    require(bundle['kind'] == 'fixture' and set(bundle) == {
        'version', 'kind', 'manifest_sha256', 'checkpoint_sha256', 'gate_sha256'}, 'not a planted bundle')
    manifest, checkpoint = root / 'train.json', root / 'fixture.jxm'
    require(not manifest.is_symlink() and not checkpoint.is_symlink(), 'fixture symlink')
    require(digest(GATE) == bundle['gate_sha256'], 'gate digest mismatch')
    cfg = read(GATE)['config']
    require(identity(cfg) == run.CONFIG_LOCK, 'config drift')
    require(digest(manifest) == bundle['manifest_sha256'], 'fixture manifest digest mismatch')
    expected, panels = planted(cfg)
    require(read(manifest) == expected, 'not a planted train manifest')
    tree = model.load_checkpoint(checkpoint, 31, 41, 'J+P', bundle['manifest_sha256'],
                                 bundle['checkpoint_sha256'])
    return cfg, tree, panels


def select(cfg, tree, panels):
    """Full JXE census first; its internal row-zero diagnostics aren't case selection."""
    cases, failures = [], []
    modes = ('off', *(m for m in run.MODES if m != 'off'))
    for (task, length), panel in panels.items():
        _, rows, _ = panel
        arrays = run.evaluate(tree, 'J+P', panel, cfg, f'{FIT}-{task}-{length}', None, [])
        first = [next(i for i, row in enumerate(rows) if row['stratum'] == s) for s in STRATA]
        for arm, mode, delay, world in product(run.ARMS, modes, (3, 0), range(2)):
            cell = run.MODES.index(mode), cfg['delays'].index(delay), world
            scores = arrays[arm+'_score'][cell]
            traces = arrays[arm+'_trace'][cell]
            bad = np.flatnonzero(~scores[:, 1])
            key = dict(task=task, length=length, arm=arm, mode=mode, delay=delay, world=world)
            failures.append(dict(**key, history=rows[bad[0]]['key'] if len(bad) else None))
            for i in dict.fromkeys([*first, *map(int, bad[:1])]):
                row = rows[i]
                cases.append((dict(**key, history=row['key'], stratum=row['stratum'],
                                   first_failure=bool(len(bad) and bad[0] == i)),
                              i, traces[i].tolist(), scores[i].tolist()))
    return cases, failures


def replay_case(tree, panel, key, i, expected, score):
    colors, rows, service = panel
    _, _, family, goal, hyp, slot = rows[i]['key']
    arm, mode, world = key['arm'], key['mode'], key['world']
    source = (family+1) % len(colors) if arm == 'scrambled-prediction' else family
    prediction = run.forecast(tree, jx_data.present(colors[source], hyp, slot), goal, 'J+P')
    valid = bool(prediction.unique.all())
    if source != family:
        original = run.forecast(tree, jx_data.present(colors[family], hyp, slot), goal, 'J+P')
        valid = valid and bool(original.unique.all())
    display = np.asarray(prediction.display)

    def serve(_, w, m, offset):
        return jx_truth.reply(service[i], w, m, offset)

    trace, state = run.episode(tree['policy'], display[None], np.array([valid]), model._arms('J+P')[1],
                               arm, mode, world, key['delay'], None if mode == 'off' else serve)
    require(trace[0].tolist() == expected, 'single case diverged from JXE')
    action, credits, reply, finish = expected
    probe = action-7 if 8 <= action <= 10 else None
    choice = finish if probe else action
    refusal = finish == 8 if probe else action == 11
    outcome = f'commit {choice}' if 0 <= choice < 8 else 'refuse' if refusal else 'failed'
    slots = np.where(np.asarray(prediction.unique), display.argmax(-1), -1).tolist()
    text = (f'forecasts={slots} opening={action} probe={probe} credits={credits} reply={reply} '
            f'finish={finish} outcome={outcome} unsupported_commit={score[5]} '
            f'truth={rows[i]["targets"][world]} strict={score[1]}')
    # Scripted controls have a display (and possibly a reply), not a GRU state.
    snapshot = np.asarray(prediction.final).ravel()
    if valid:
        snapshot = np.concatenate((snapshot, state))
    return text, snapshot.astype(np.float32)


def render_pass(renderer, tree, panels, cases, pin, sink=None):
    gate, entered = Event(), Event()

    def draw(vector):
        if renderer == 'blocked':
            entered.set()
            gate.wait()
        return run.render(vector)

    stream = None if renderer == 'off' else ExpressionStream(draw)
    blocks, times = [], []
    start = perf_counter_ns()
    try:
        for q, (key, i, expected, score) in enumerate(cases):
            before = perf_counter_ns()
            text, state = replay_case(tree, panels[key['task'], key['length']], key, i, expected, score)

            def deliver(segment):
                block = dict(**vars(segment), key=dict(bundle=pin, **key), trace=expected,
                             latent_sha256=sha256(state.tobytes()).hexdigest())
                blocks.append(block)
                if sink is not None:
                    print(json.dumps(block), file=sink, flush=True)

            emit_response_segment(stream, response_id=q, segment_index=0, text=text, latent=state,
                                  source='jx-prediction+final-active-state', authorship='host', deliver=deliver)
            times.append(perf_counter_ns()-before)
        done = perf_counter_ns()-start
        if renderer == 'blocked':
            require(entered.wait(5) and not stream.results(), 'renderer not blocked through text')
    finally:
        gate.set()
        tiles = stream.close() if stream else []
    if stream:
        require([(t.query_id, t.segment_index) for t in tiles] ==
                [(b['response_id'], b['segment_index']) for b in blocks], 'tile coverage/order')
    return blocks, tiles, dict(text_ns=done, total_ns=perf_counter_ns()-start,
                               case_ns_p50_p95=np.percentile(times, [50, 95]).tolist(),
                               transcript_sha256=identity(blocks), tiles=len(tiles))


def replay_joint(args, bundle, pin, argv):
    require(args.seed == 41 and args.task == run.TASKS and args.retrieval == run.RETRIEVAL and
            args.modes == run.MODES and args.worlds == 'both' and args.delays == (0, 3) and
            args.arms is None and args.renderer is None, 'JXV-1 requires the full protocol matrix')
    require(jax.default_backend() == 'cpu', 'JXV requires JAX_PLATFORMS=cpu')
    out = args.output
    with jax.default_matmul_precision('highest'):
        cfg, tree, panels = inputs(args.bundle, bundle, pin)
        out.mkdir(parents=True, exist_ok=False)
        cases, failures = select(cfg, tree, panels)
        off, _, baseline = render_pass('off', tree, panels, cases, pin)
        with (out / 'text.jsonl').open('x') as sink:
            live, tiles, on = render_pass('on', tree, panels, cases, pin, sink)
        stalled, delayed, blocked = render_pass('blocked', tree, panels, cases, pin)
        require(off == live == stalled, 'renderer-dependent text or actions')
        require(all(np.array_equal(a.rgb, b.rgb) for a, b in zip(tiles, delayed, strict=True)),
                'renderer-dependent pixels')
        inputs(args.bundle, bundle, pin)
    np.save(out / 'tiles.npy', np.stack([t.rgb for t in tiles]), allow_pickle=False)
    (out / 'failures.json').write_text(json.dumps(failures))
    receipt = dict(version='JXV-1', kind=bundle['kind'], fit=FIT, joint_pass=None,
                   bundle=str(args.bundle.resolve()), bundle_sha256=pin, output=str(out.resolve()),
                   command=shlex.join(argv), exit=0,
                   checkpoint_sha256=bundle['checkpoint_sha256'], gate_sha256=bundle['gate_sha256'],
                   manifest_sha256=bundle['manifest_sha256'], cohort=bundle.get('cohort_id'),
                   blocks=len(live), tiles=len(tiles), ordered_coverage=True, identical_text_actions=True,
                   all_text_before_unblock=True, renderers=dict(off=baseline, on=on, blocked=blocked),
                   first=live[0], files={k: digest(out / k) for k in ('tiles.npy', 'text.jsonl', 'failures.json')})
    (out / 'receipt.json').write_text(json.dumps(receipt, sort_keys=True, allow_nan=False))
    print(json.dumps(receipt, sort_keys=True))
