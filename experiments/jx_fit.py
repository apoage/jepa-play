"""JXF | A4b | build | Can paired register fits isolate the predictor?

JXF-2 | A4b | build | Can last-only joint fits satisfy the JXE receipt contract?
JXFB | A4b | build | Does the CPU gate include startup through process exit?
Only the launch path needs the separately reviewed experiments.jx_run manifest.
Fit emits candidates; an external review, not the builder, supplies review.json.
"""

import argparse
from functools import partial
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import resource
import time

from tools.jx_lane import FIT_CPU, JX_CPU, charge, check_budget

IMPORTED = time.monotonic()
ORIGIN = float(os.environ.get('JX_PROCESS_START', IMPORTED))
if not 0 < ORIGIN <= IMPORTED:
    raise ValueError('invalid process start')

import jax
import jax.numpy as jnp
import numpy as np
import optax

from jepa_play import a3_models, a4b_policy, jx_model, readiness
from jepa_play.readiness import digest, identity, require

PREDICTOR_STEPS = 1500
PREDICTOR_BATCH = 64
POLICY_STEPS = 2048
POLICY_BATCH = 128
HISTORY_COUNT = 14400
_seed_started = False


def check_frozen_protocol(path=Path('notes/results/jx-joint-protocol.md')):
    """Fail if the protocol text underlying these constants has drifted."""
    text = Path(path).read_text(encoding='utf-8')
    required = (
        'Pair 31↔41, 32↔42, 33↔43, 34↔44, 35↔45.',
        '1,500 updates ×64', '2,048 updates ×128',
        'PCG64(1714000+policy seed)', 'EMA .99 old after update',
        'Adam lr .001, betas .9/.999, epsilon 1e−8 outside root',
    )
    if (digest(Path(path)) != '0ea9243d645ce6337f2dd197ec96eccac98e9ea7ea843c5d72b4654b9cd4fbc6'
            or any(fragment not in text for fragment in required)):
        raise ValueError('frozen protocol drift')
    if (a3_models.STEPS, a3_models.BATCH) != (PREDICTOR_STEPS, PREDICTOR_BATCH):
        raise ValueError('predictor constants drift')
    if jx_model.PAIRS != dict(zip(range(31, 36), range(41, 46), strict=True)):
        raise ValueError('seed pairing drift')
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def policy_schedule(seed, history_count=HISTORY_COUNT, *, steps=POLICY_STEPS, batch=POLICY_BATCH):
    """Four sequential PCG64 draws; explicit dimensions allow tiny fixtures."""
    if type(seed) is not int or seed not in a4b_policy.SEEDS:
        raise ValueError('invalid policy seed')
    if any(type(n) is not int or n <= 0 for n in (history_count, steps, batch)):
        raise ValueError('invalid schedule dimensions')
    rng = np.random.Generator(np.random.PCG64(1714000 + seed))
    return a4b_policy.Draws(*(rng.integers(n, size=(steps, batch), dtype=np.int64)
                              for n in (history_count, 2, 5, 3)))


def schedule_digest(draws):
    """Bind names, dimensions and little-endian array bytes in declared order."""
    digest = hashlib.sha256()
    for name, array in zip(a4b_policy.Draws._fields, draws, strict=True):
        a = np.asarray(array)
        if a.dtype != np.int64 or a.ndim != 2:
            raise ValueError('invalid draw array')
        digest.update(name.encode('ascii') + b'\0')
        digest.update(np.asarray(a.shape, dtype='<i8').tobytes())
        digest.update(a.astype('<i8', copy=False).tobytes())
    return digest.hexdigest()


def require_isolated(policy_loss, predictor):
    """Reject nonfinite or nonzero policy-loss gradients to predictor leaves."""
    value, grads = jax.value_and_grad(policy_loss)(predictor)
    if not np.isfinite(np.asarray(value)).all():
        raise ValueError('nonfinite policy loss')
    for leaf in jax.tree.leaves(grads):
        array = np.asarray(leaf)
        if not np.isfinite(array).all() or np.any(array != 0):
            raise ValueError('policy gradient reaches predictor')


def write(path, obj):
    with path.open('x') as out:
        json.dump(obj, out, sort_keys=True, allow_nan=False)


def leaf_hash(tree):
    h = hashlib.sha256()
    for leaf in jax.tree.leaves(tree):
        h.update(np.asarray(leaf, '<f4').tobytes())
    return h.hexdigest()


def clock():
    return time.monotonic() - ORIGIN


def elapsed(start=0.):
    wall = clock() - start
    return dict(cpu=wall, wall=wall)  # one reserved core, including waits


def first_gate(base, first, shared):
    # Before policy timing, price all updates and dry passes at the cold
    # predictor rate. Charge imports/train I/O once per seed, not per arm.
    arms = len(a3_models.ARMS)
    updates = arms * (PREDICTOR_STEPS + 100) + len(jx_model.RECIPES) * POLICY_STEPS
    rate = (first['cpu'] - shared) / 100
    lock_cpu = charge(base.parent / 'lock-cost.json')
    matrix = lock_cpu + len(jx_model.PAIRS) * (shared + updates * rate)
    write(base / 'first100.json', dict(first, shared_cpu=shared, proxy_cpu_per_update=rate,
          projected_matrix_cpu=matrix, lock_cpu=lock_cpu, jx_cap=JX_CPU, fit_cap=FIT_CPU))
    check_budget(matrix)


def train_data(root, frozen):
    path = root / 'manifest.json'
    require(digest(path) == frozen['worlds'], 'stale worlds')
    data = readiness.read(path)
    require(data['schema'] == 'JXW-2', 'world schema')
    for name, sha in data['sha256'].items():
        if name.startswith('train/'):
            require(digest(root / name) == sha, 'stale train: ' + name)
    panel, histories = {}, {}
    for length in a3_models.LENGTHS:
        base = root / 'train' / str(length)

        def load(field):
            return np.load(base / (field+'.npy'), allow_pickle=False)

        panel[length] = a3_models.Batch(*(load(k) for k in a3_models.Batch._fields))
        colors, service = load('colors'), load('service')
        rows = readiness.read(base / 'histories.json')
        n = 66 if length == 1 else frozen['config']['quota']
        keys = [['register', length, i, g, h, s] for i, g, h, s in
                itertools.product(range(n), range(8), range(2), range(2))]
        require([r['key'] for r in rows] == keys and colors.shape == (n, 2, 8, length)
                and service.shape == (len(keys), 2, 3) and service.dtype == np.int32
                and service.min() >= 0 and service.max() < 8, 'train layout')
        histories[length] = colors, rows, service
    a3_models.validate(panel)
    return panel, histories


def displays(predictor, histories, arm):
    """One clean JXM call per history, in RAM only; truth strata for reporting only."""
    from experiments.jx_data import present

    tables, services, strata = [], [], []
    forward = jax.vmap(partial(jx_model.predict, arm=arm), in_axes=(None, 0, 0, 0))
    for colors, rows, service in histories.values():
        starts, words, goals = [], [], []
        for row in rows:
            _, _, i, g, h, s = row['key']
            payload = present(colors[i], h, s)
            starts.append(payload['starts'])
            words.append(payload['colors'])
            goals.append([(g+j) % 8 for j in range(4)])
            strata.append(row['stratum'])
        result = forward(predictor, np.stack(starts), np.stack(words), np.array(goals, np.int32))
        result = jax.device_get(result)
        for fields in zip(*result, strict=True):
            jx_model.audit(jx_model.Forecast(*fields), arm, training=True)
        tables.append(result.display)
        services.append(service)
    table = np.concatenate(tables)
    # Honest and missing have the same opening. Other modes give identical P/S.
    targets = jax.jit(jax.vmap(lambda t: a4b_policy.opening_targets(t, True, True)))(table)
    changed = np.asarray((targets[:, 0] != targets[:, 1]).any(axis=1))
    contrast = {}
    for key in sorted(set(strata)):
        group = changed[np.asarray(strata) == key]
        contrast[key] = dict(different=int(group.sum()), histories=len(group), fraction=float(group.mean()))
    require(changed.any(), 'absent P/S contrast')
    return table, np.concatenate(services), contrast


def intervention(table, service, draws):
    idx, world, mode, probe = draws
    online = mode != 2
    read = online & (mode != 1)
    reply = np.full(len(idx), -1, np.int32)
    live = world ^ (mode == 4)
    reply[read] = service[idx[read], live[read], probe[read]]
    bills = np.where(online, probe + 1, 0)
    costs = dict(calls=int(online.sum()), reads=int(read.sum()), credits=int(bills.sum()),
                 prices=np.bincount(bills, minlength=4).tolist(), offline_reads=0)
    return (table[idx], online, mode < 3, probe.astype(np.int32), reply), costs


def finite_tree(tree):
    return jnp.all(jnp.stack([jnp.isfinite(x).all() for x in jax.tree.leaves(tree)]))


@partial(jax.jit, static_argnames=('arm',))
def predictor_update(state, batch, arm):
    # Same A3M loss and optimizer; expose the actual pre-Adam gradient norm too.
    loss, grad = jax.value_and_grad(a3_models.loss)(state.online, state.ema, batch, arm)
    delta, opt = a3_models.ADAM.update(grad, state.opt)
    online = optax.apply_updates(state.online, delta)
    ema = jax.tree.map(lambda old, new: .99*old + .01*new, state.ema, online['encoder'])
    state = a3_models.State(online, ema, opt)
    return state, (loss, optax.tree.norm(grad), optax.tree.norm(delta), finite_tree((grad, state)))


@jax.jit
def policy_gradient(params, batch, arm):
    return jax.value_and_grad(a4b_policy.objective, has_aux=True)(params, *batch, arm)


@jax.jit
def policy_update(params, opt, batch, arm):
    (loss, terms), grad = policy_gradient(params, batch, arm)
    delta, opt = a3_models.ADAM.update(grad, opt)
    params = optax.apply_updates(params, delta)
    return params, opt, (loss, optax.tree.norm(grad), optax.tree.norm(delta),
                         finite_tree((terms, grad, params, opt))), terms


def log_step(log, step, metrics):
    loss, grad, norm, finite = jax.device_get(metrics)
    require(finite and np.isfinite([loss, grad, norm]).all(), f'nonfinite update {step}')
    log.append([step, float(loss), float(grad)])
    return float(norm)


def fit_predictor(panel, seed, arm, steps=PREDICTOR_STEPS, timing=None):
    start = clock()
    initial = state = a3_models.init(seed)
    history = {'0': dict(a3_models.diagnostics(state, panel, arm), update_norm=0.)}
    log, norms, fractions = [], [], []
    batches = a3_models.batches(panel, seed, arm)
    schedule = hashlib.sha256()
    for step in range(1, steps+1):
        if step == steps//2 + 1:
            mid = clock()
        batch, changed = next(batches)
        # Successor prefixes and starts retain the clean slot order even for Sh.
        for field in (batch.x, batch.successors):
            schedule.update(np.asarray(field.shape, '<i8').tobytes())
            schedule.update(field.tobytes())
        state, metrics = predictor_update(state, batch, arm)
        norms.append(log_step(log, step, metrics))
        fractions.append((changed / len(batch.x)).tolist())
        if step == min(100, steps):
            first = elapsed()
            if timing:
                timing(first)
        if step in (750, steps):
            if step == steps:
                second_half = elapsed(mid)
            history[str(step)] = dict(a3_models.diagnostics(state, panel, arm), update_norm=norms[-1])
    require(leaf_hash(initial.online) != leaf_hash(state.online), 'unchanged predictor')
    require(int(state.opt[0].count) == steps, 'predictor step')
    return state, log, dict(history=history, changed_fractions=fractions, norms=norms,
                            paired_rows=schedule.hexdigest(), second_half=second_half,
                            initial=leaf_hash(initial.online), first_100=first, total=elapsed(),
                            start=start, incremental_100=first['cpu']-start)


def fit_policy(params, table, service, draws, arm, window=128):
    start = clock()
    initial = leaf_hash(params)
    opt = a3_models.ADAM.init(params)
    log, terms, bills, norms = [], [], [], []
    for step, row in enumerate(zip(*draws, strict=True), 1):
        if step == len(draws.history)//2 + 1:
            mid = clock()
        batch, cost = intervention(table, service, row)
        params, opt, metrics, parts = policy_update(params, opt, batch, arm)
        norms.append(log_step(log, step, metrics))
        terms.append(np.asarray(parts).tolist())
        bills.append(cost)
        if step == min(100, len(draws.history)):
            first = elapsed()
    require(initial != leaf_hash(params) and int(opt[0].count) == len(draws.history), 'policy step/change')
    losses = np.asarray(log)[:, 1]
    return params, opt, log, dict(initial=initial, terms=terms, bills=bills, norms=norms, second_half=elapsed(mid),
                                  first_mean=float(losses[:window].mean()), last_mean=float(losses[-window:].mean()),
                                  first_100=first, total=elapsed(), start=start,
                                  incremental_100=first['cpu']-start)


def dry_policy(params, table, service, draws):
    start = clock()
    for row in itertools.islice(zip(*draws, strict=True), 100):
        batch, _ = intervention(table, service, row)
        result = policy_gradient(params, batch, a4b_policy.P)
        jax.block_until_ready(result)
    require(bool(finite_tree(result)), 'nonfinite dry timing')
    return elapsed(start)


def save_final(directory, frozen, seed, recipe, state, params, opt, draws, logs, report):
    partner = jx_model.PAIRS[seed]
    require(directory.name == f'{seed}-{partner}-{recipe}', 'wrong fit directory')
    directory.mkdir()
    tree = dict(predictor=dict(online=state.online, ema=state.ema), policy=params)
    sha = jx_model.save_checkpoint(directory / 'final.jxm', tree, seed, partner, recipe, frozen['worlds'])
    # A3M batches and A4C draws replay exactly by PCG64 seed + completed count.
    # Save the two complete Adam pytrees in template order; parameters live only in final.jxm.
    leaves = jax.tree.leaves((state.opt, opt))
    with (directory / 'resume.npz').open('xb') as f:
        np.savez(f, *leaves, seeds=np.array([seed+1000, seed+2000, partner+1714000]),
                 completed=np.array([len(logs['predictor']), len(logs['policy'])]))
    write(directory / 'updates.json', logs)
    write(directory / 'diagnostics.json', dict(report, optimizer_bytes=sum(x.nbytes for x in leaves),
          peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    evidence = {k: digest(directory / k) for k in ('updates.json', 'resume.npz', 'diagnostics.json')}
    receipt = dict(kind='jx', fit=directory.name, manifest=identity(frozen), sources=frozen['sources'],
                   checkpoint_sha256=sha, seed=seed, policy_seed=partner, recipe=recipe,
                   schedule=schedule_digest(draws), leaves={k: leaf_hash(t) for k, t in tree.items()},
                   evidence=evidence, verdict='pending', reasons=['external review required'])
    write(directory / 'candidate.json', receipt)
    return receipt


def restore(directory, frozen, receipt, expected_id):
    require(identity(receipt) == expected_id and receipt['manifest'] == identity(frozen), 'stale receipt')
    seed, partner, recipe = (receipt[k] for k in ('seed', 'policy_seed', 'recipe'))
    require(directory.name == receipt['fit'] == f'{seed}-{partner}-{recipe}', 'fit identity')
    for name in ('updates.json', 'resume.npz', 'diagnostics.json'):
        require(digest(directory / name) == receipt['evidence'][name], 'stale evidence')
    tree = jx_model.load_checkpoint(directory / 'final.jxm', seed, partner, recipe, frozen['worlds'],
                                    receipt['checkpoint_sha256'])
    require(receipt['leaves'] == {k: leaf_hash(v) for k, v in tree.items()}, 'wrong leaves')
    template = (a3_models.ADAM.init(tree['predictor']['online']), a3_models.ADAM.init(tree['policy']))
    refs, structure = jax.tree.flatten(template)
    steps = [n for n, _ in frozen['config']['updates']]
    with np.load(directory / 'resume.npz', allow_pickle=False) as archive:
        require(np.array_equal(archive['completed'], steps) and np.array_equal(
            archive['seeds'], [seed+1000, seed+2000, partner+1714000]), 'resume cursor')
        values = [archive[f'arr_{i}'] for i in range(len(refs))]
        require(all(a.shape == b.shape and a.dtype == b.dtype and np.isfinite(a).all()
                    for a, b in zip(values, refs, strict=True)), 'resume state')
    opts = jax.tree.unflatten(structure, list(map(jnp.asarray, values)))
    require([int(opt[0].count) for opt in opts] == steps, 'optimizer count')
    return tree, opts


def fit_seed(root, frozen, panel, histories, seed, lock_id):
    global _seed_started
    require(not _seed_started, 'second fit_seed would reset process accounting')
    _seed_started = True
    partner = jx_model.PAIRS[seed]
    draws = policy_schedule(partner)
    initial = jx_model.initialize(seed)
    require(sum(len(rows) for _, rows, _ in histories.values()) == HISTORY_COUNT, 'history count')
    base = root / str(seed)
    base.mkdir()
    shared = clock()
    lock_cpu = charge(root / 'lock-cost.json')
    paired = None
    for arm in a3_models.ARMS:
        def timing(first):
            write(base / f'{arm}-100.json', first)
            if paired is None:
                first_gate(base, first, shared)

        state, pred_log, info = fit_predictor(panel, seed, arm, timing=timing)
        write(base / f'{arm}.json', dict(info, updates=pred_log))
        if paired is None:
            paired = info['paired_rows']
        require(paired == info['paired_rows'], 'predictor pair drift')
        require(info['initial'] == leaf_hash(initial['predictor']['online']), 'predictor initialization')
        require(not info['history'][str(PREDICTOR_STEPS)]['failures'], f'{arm} predictor gate')
        predictor = dict(online=state.online, ema=state.ema)
        before = leaf_hash(predictor)
        t = clock()
        table, service, contrast = displays(predictor, histories, arm)
        forecast_cost = elapsed(t)
        dry = dry_policy(initial['policy'], table, service, draws)
        # Forecast census, dry pass and reporting in addition to cold updates.
        overhead = clock() - info['total']['cpu']
        projection = (shared + (info['incremental_100'] * PREDICTOR_STEPS / 100 + overhead)
                      * len(a3_models.ARMS) + dry['cpu'] * POLICY_STEPS / 100 * len(jx_model.RECIPES))
        matrix = lock_cpu + projection * len(jx_model.PAIRS)
        write(base / f'{arm}-timing.json', dict(dry=dry, forecast=forecast_cost, overhead=overhead,
              projected_seed_cpu=projection, projected_matrix_cpu=matrix))
        check_budget(matrix)
        for recipe in jx_model.RECIPES:
            pred, policy = jx_model._arms(recipe)
            if pred != arm:
                continue
            params, opt, log, stats = fit_policy(initial['policy'], table, service, draws, policy)
            require(before == leaf_hash(predictor), 'predictor changed during policy fit')
            report = dict(lock=lock_id, predictor=info, policy=stats, contrast=contrast,
                          forecast=forecast_cost, dry=dry, projected_seed_cpu=projection,
                          predictor_sha256=before, shared_predictor=arm, pre_save_elapsed=elapsed())
            directory = root / f'{seed}-{partner}-{recipe}'
            save_final(directory, frozen, seed, recipe, state, params, opt, draws,
                       dict(predictor=pred_log, policy=log), report)
            write(directory / 'saved.json', elapsed())
            require(stats['last_mean'] < stats['first_mean'], 'policy loss gate')


def seal(root, frozen, lock_id):
    from experiments import jx_run

    cfg = frozen['config']
    cpu = charge(root / 'lock-cost.json') + sum(
        charge(root / str(s) / 'complete.json') for s in jx_model.PAIRS)
    check_budget(cpu + clock())
    receipts, partners = {}, {}
    for name, seed, partner, recipe in jx_run.fits(cfg):
        directory = root / name
        candidate = readiness.read(directory / 'candidate.json')
        review = readiness.read(directory / 'review.json')
        restore(directory, frozen, candidate, review['candidate_id'])
        info = readiness.read(directory / 'diagnostics.json')
        require(info['lock'] == lock_id and not info['predictor']['history'][str(PREDICTOR_STEPS)]['failures'],
                'lock or predictor gate')
        require(candidate['schedule'] == jx_run.schedule_hash(cfg, partner, HISTORY_COUNT), 'schedule')
        key = seed, recipe.split('+')[0]
        sha = candidate['leaves']['predictor']
        require(sha == partners.setdefault(key, sha) == info['predictor_sha256'], 'predictor pairing')
        receipts[name] = dict(candidate, evidence=jx_run.evidence(directory, cfg), verdict='pass', reasons=[])
    for name, receipt in receipts.items():
        write(root / name / 'receipt.json', receipt)
    cohort = dict(manifest=frozen, receipts={k: identity(v) for k, v in receipts.items()})
    check_budget(cpu + clock())
    write(root / 'pre-seal.json', dict(cpu=cpu))
    write(root / 'pending-cohort.json', cohort)
    print(identity(cohort))


def main():
    from experiments import jx_run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('lock', 'fit', 'seal'))
    parser.add_argument('root', type=Path)
    parser.add_argument('--worlds', type=Path)
    parser.add_argument('--seed', type=int, choices=jx_model.PAIRS)
    parser.add_argument('--lock-id')
    args = parser.parse_args()
    frozen = jx_run.manifest()
    cfg = frozen['config']
    require(cfg['protocol_sha256'] == check_frozen_protocol() and cfg['updates'] == [
        [PREDICTOR_STEPS, PREDICTOR_BATCH], [POLICY_STEPS, POLICY_BATCH]] and cfg['window'] == 128
        and cfg['schedule'] == 1714000 and cfg['ema'] == .99 and cfg['adam'] == [.001, .9, .999, 1e-8],
        'frozen fit drift')
    lock = dict(manifest=frozen, fit_sources={p: digest(Path(p)) for p in
                ('experiments/jx_fit.py', 'tools/jx_fits.sh', 'tools/jx_lane.py', 'tests/test_jx_fit.py')},
                python=platform.python_version(), numpy=np.__version__, jax=jax.__version__, optax=optax.__version__)
    if args.action == 'lock':
        print(identity(lock))
        return
    require(args.lock_id == identity(lock), 'missing or stale pre-fit lock')
    require('JX_PROCESS_START' in os.environ, 'use tools/jx_fits.sh for exit accounting')
    require(len(os.sched_getaffinity(0)) == 1 and jax.default_backend() == 'cpu', 'pin one CPU')
    if args.action == 'seal':
        seal(args.root, frozen, args.lock_id)
        return
    require(args.seed is not None and args.worlds is not None, 'missing seed or train root')
    with jax.default_matmul_precision('highest'):
        fit_seed(args.root, frozen, *train_data(args.worlds, frozen), args.seed, args.lock_id)


if __name__ == '__main__':
    main()
