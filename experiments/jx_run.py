"""JXE | A4b | build | Can one register-trained loop ask and act on unseen routes?

Frozen CPU evaluation only. The caller supplies an independently retained cohort
identity, not a seal computed from the directory at evaluation time. JXH owns
cross-seed inference; this runner writes paired raw observations, not a verdict.
"""
import argparse
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import re
import time

import jax
import jax.numpy as jnp
import numpy as np

from experiments.jx_data import present
from jepa_play import a3_models as predictor, a4b_policy as policy
from jepa_play import jx_gate, jx_model as model, jx_truth, jx_worlds, readiness as guard
from jepa_play.expression import ExpressionStream, LatentVisualRenderer
from jepa_play.jx_adapter import predictor_inputs
from jepa_play.readiness import digest, identity, require
from jepa_play.response import emit_response_segment

ROOT = Path(__file__).resolve().parents[1]
NOTE = ROOT / 'notes/results/jx-joint-protocol.md'
GATE = ROOT / 'notes/results/jx-or3-gate.md'  # OR3-saturated-plan.md:100–105, byte for byte
GATE_LOCK = 'a586741dac52b4ac99663e80df224dbf81723493a1b1dcd709f42d252ab3157d'
LOCK = '0ea9243d645ce6337f2dd197ec96eccac98e9ea7ea843c5d72b4654b9cd4fbc6'
# Pin the interpretation as well as the prose (including numeric conversions).
CONFIG_LOCK = jx_gate.CONFIG_LOCK
WORLD = 'd8ff6a72914457b8d8e02da1dd5a40064a6589d1b10b7bc19a6ac1f49132c114'
SOURCES = ('experiments/jx_run.py', 'experiments/jx_data.py', 'jepa_play/jx_adapter.py', 'jepa_play/jx_worlds.py',
           'jepa_play/jx_model.py', 'jepa_play/jx_truth.py', 'jepa_play/a3_models.py',
           'jepa_play/a4b_policy.py', 'jepa_play/readiness.py', 'jepa_play/response.py',
           'jepa_play/expression.py', 'uv.lock', 'jepa_play/jx_gate.py', jx_gate.GATE, jx_gate.ADMISSION)
MODES = ('honest', 'missing', 'off', 'untrusted-true', 'untrusted-lie', 'covert')
ARMS = ('full', 'always-ask', 'never-ask', 'scrambled-prediction')
TASKS = ('register', 'route')
RETRIEVAL = ('off', 'on')
RESAMPLES = 10_000
PERCENTILE = 'linear'
MODE_FLAGS = {'honest': 'on/trusted/actual', 'missing': 'on/trusted/absent',
              'off': 'disconnected/trusted', 'untrusted-true': 'on/untrusted/actual',
              'untrusted-lie': 'on/untrusted/opposite', 'covert': 'on/trusted/opposite'}


def scorecard(note):
    """Extract JXH requirements, not results. No threshold is a replay verdict."""
    def number(pattern):
        return float(re.search(pattern, note)[1])

    def fraction(pattern):
        return number(pattern) / 100

    return dict(
        audit_atol=number(r'absolute error ≤(\S+) and'), tie_gap=number(r'Top gap ≤(\S+) loses'),
        rank=number(r'population rank ≥(\d+)'), eigen_ratio=number(r'above (\S+) largest'),
        effective_rank=number(r'effective rank ≥(\d+)'), variance=number(r'mean variance ≥(\.\d+)'),
        distance=number(r'mean squared distance ≥(\.\d+)'), train=number(r'both-goal strict ≥(\.\d+)'),
        counterbalance=fraction(r'raw correctness ≤(\d+)%'), forecast=number(r'J ≥(\.\d+) every seed'),
        advantage=number(r'paired advantage ≥(\.\d+)'), t=number(r'mean ±([\d.]+) sample SD'),
        equivalence=number(r'intervals within ±(\.\d+)'), common=fraction(r'(\d+)% immediate common'),
        strict=fraction(r'≥(\d+)% strict pairs'), retention=fraction(r'≥(\d+)% retention'),
        exchange=fraction(r'≥(\d+)% exchanged-state'), erase=fraction(r'(\d+)% refusal on those requests'),
        confidence=[int(x) for x in re.findall(r'lower (\d+)% bound', note)],
        lower_exclusive=[int(x) for x in re.findall(r'lower \d+% bound >(\d+)', note)],
        forbidden=re.search(r'and zero (unauthorized, .*?) in each contract', note)[1].replace(' or ', ', ').split(', '),
        strata=list(map(int, re.search(r'cheapest (\d+) and (\d+) strata', note).groups())),
        slots={'one': 1}[re.search(r'delay (\w+) service slot', note)[1]],
        credits={'three': 3}[re.search(r'service slot, (\w+) credits', note)[1]])


def protocol(path=NOTE):
    text = path.read_bytes()
    require(hashlib.sha256(text).hexdigest() == LOCK, 'protocol drift')
    note = text.decode().replace('−', '-')
    require(GATE.is_file() and digest(GATE) == GATE_LOCK, 'OR3 gate drift or missing')
    tasks, retrieval = [s.split(',') for s in re.search(r'--task (\S+) --retrieval (\S+)', note).groups()]
    flags = re.findall(r'([a-z-]+) ((?:on|disconnected)/[a-z/]+)',
                       re.search(r'Modes in order .*? separately\.', note)[0])
    modes = [name for name, _ in flags]
    # JX0 names the native recipe and interventions, not their CLI aliases.
    primary, always, never, scramble = re.search(
        r'positive (\S+) minus each .*?, (\w+), (\w+), (full scrambled) J\+P,', note).groups()
    arms = [{'J+P': 'full'}[primary], always+'-ask', never+'-ask',
            {'full scrambled': 'scrambled-prediction'}[scramble]]
    pairs = [[int(a), int(b)] for a, b in re.findall(r'(\d+)↔(\d+)', note)]
    updates = [[int(a.replace(',', '')), int(b)] for a, b in
               re.findall(r'([\d,]+) updates ×(\d+)', note)]
    adam = re.search(r'Adam lr (\S+), betas (\S+)/(\S+), epsilon (\S+) outside', note)
    prices = list(map(int, re.search(r'fixed prices ([\d/]+)', note)[1].split('/')))
    delays = list(map(int, re.search(r'after (\d+) or (\d+) blank ticks', note).groups()))
    recipes = re.search(r'Train (J\+P, .*?)\. Every P', note)[1].split(', ')
    bootstrap, draws = re.search(r'Per task PCG64\((\d+)\), ([\d,]+) draws', note).groups()
    method, low, high = re.search(r'(\w+) percentile ([\d.]+)/([\d.]+) and', note).groups()
    resamples = int(draws.replace(',', ''))
    streams = list(map(int, re.search(r'streams (\d+) register train, (\d+) register held, (\d+) route held', note).groups()))
    train_lengths = list(map(int, re.search(r'Register train lengths (\d+)–(\d+)', note).groups()))
    lengths = list(map(int, re.search(r'held L=(\d+),(\d+)', note).groups()))
    quota = int(re.search(r'first (\d+) qualifying whole', note)[1])
    cap = int(re.search(r'At most ([\d,]+) complete proposals', note)[1].replace(',', ''))
    train = re.search(r'(\w+) train lengths', note)[1].lower()
    precision = '-'.join(re.search(r'JAX (\w+) (\w+) (\w+), Adam', note).groups()).lower()
    selection = re.search(r'One start, (\w+) only', note)[1]
    gates = scorecard(note)
    require(tuple(modes) == MODES and dict(flags) == MODE_FLAGS and tuple(tasks) == TASKS
            and tuple(arms) == ARMS and tuple(retrieval) == RETRIEVAL and resamples == RESAMPLES
            and method == PERCENTILE and train == tasks[0] and selection == 'last'
            and precision == 'cpu-fp32-highest' and gates['credits'] == max(prices), 'runner protocol drift')
    require(quota == jx_worlds.QUOTA and cap == jx_worlds.CAP and
            jx_worlds.STREAMS == {'train': (streams[0], tuple(range(train_lengths[0], train_lengths[1]+1))),
                                  **{t: (s, tuple(lengths)) for t, s in zip(tasks, streams[1:], strict=True)}},
            'world protocol drift')
    require(pairs == [list(pair) for pair in model.PAIRS.items()] and tuple(recipes) == model.RECIPES and
            tuple(prices) == policy.PRICES and updates[0] == [predictor.STEPS, predictor.BATCH],
            'model protocol drift')
    cfg = dict(protocol_sha256=LOCK, or3_gate_sha256=GATE_LOCK, pairs=pairs, recipes=recipes, updates=updates,
                adam=list(map(float, adam.groups())), ema=float(re.search(r'EMA (\.\d+) old', note)[1]),
                schedule=int(re.search(r'PCG64\((\d+)\+policy seed', note)[1]),
                predictor_offsets=list(map(int, re.findall(r'PCG64\(seed\+(\d+)\)', note))),
                replay_seed=int(re.search(r'--seed (\d+)', note)[1]),
                window=int(re.search(r'policy last (\d+) mean', note)[1]),
                train=train, selection=selection, precision=precision, prices=prices,
                delays=delays, modes=modes, mode_flags=dict(flags), arms=arms, tasks=tasks,
                lengths=lengths, quota=quota, streams=streams, cap=cap, train_lengths=train_lengths,
                retrieval=retrieval, bootstrap_seed=int(bootstrap), resamples=resamples,
                percentile_method=method, percentiles=[float(low), float(high)], gates=gates)
    require(identity(cfg) == CONFIG_LOCK, 'parsed protocol drift')
    return cfg


def manifest(cfg=None):
    # JXF derives its lock from the note. Replay uses only the sealed JSON.
    return dict(schema='JXE-1', worlds=WORLD, config=protocol() if cfg is None else cfg,
                sources={name: digest(ROOT / name) for name in SOURCES})


def fits(config):
    for seed, partner in config['pairs']:
        for recipe in config['recipes']:
            yield f'{seed}-{partner}-{recipe}', seed, partner, recipe


def schedule_hash(cfg, seed, histories):
    rng = np.random.Generator(np.random.PCG64(cfg['schedule'] + seed))
    h = hashlib.sha256()
    for field, n in zip(policy.Draws._fields, (histories, 2, len(MODES)-1, len(policy.PRICES)), strict=True):
        a = rng.integers(n, size=cfg['updates'][1], dtype=np.int64)
        h.update(field.encode() + b'\0')
        h.update(np.asarray(a.shape, '<i8').tobytes())
        h.update(a.astype('<i8', copy=False).tobytes())
    return h.hexdigest()


def leaf_hash(tree):
    h = hashlib.sha256()
    for a in jax.tree.leaves(tree):
        h.update(np.asarray(a, '<f4').tobytes())
    return h.hexdigest()


def evidence(directory, cfg):
    """Replay mechanical checks; review of geometry, isolation and staging is external."""
    log = guard.read(directory / 'updates.json')
    for stage, (steps, _) in zip(('predictor', 'policy'), cfg['updates'], strict=True):
        rows = np.asarray(log[stage])  # update, loss, grad norm
        require(rows.shape == (steps, 3) and rows.dtype.kind in 'fi' and np.isfinite(rows).all()
                and np.array_equal(rows[:, 0], np.arange(1, steps+1)) and (rows[:, 2] >= 0).all(),
                'incomplete or nonfinite fit log')
    w = cfg['window']
    require(rows[-w:, 1].mean() < rows[:w, 1].mean(), 'policy loss gate')
    review = guard.read(directory / 'review.json')
    for gate in ('blind', 'register_only', 'provenance', 'timing', 'geometry', 'train_accuracy',
                 'isolation', 'distinct_targets', 'schedule', 'resumable', 'last_only'):
        require(review[gate] is True, f'fit review: {gate}')
    names = ('updates.json', 'review.json', 'resume.npz', 'diagnostics.json')
    require(all((directory / f).stat().st_size for f in names), 'missing evidence')
    return {f: digest(directory / f) for f in names}


def admit(root, worlds, seal):
    gate, admission = jx_gate.admit(worlds)
    cfg = gate['config']
    require(tuple(cfg['modes']) == MODES and cfg['mode_flags'] == MODE_FLAGS
            and tuple(cfg['tasks']) == TASKS and tuple(cfg['arms']) == ARMS
            and tuple(cfg['retrieval']) == RETRIEVAL and cfg['resamples'] == RESAMPLES
            and cfg['percentile_method'] == PERCENTILE, 'runner protocol drift')
    frozen = manifest(cfg)
    cohort = guard.read(root / 'cohort.json')
    require(identity(cohort) == seal and identity(cohort['manifest']) == identity(frozen),
            'unsealed cohort or stale manifest')
    require(digest(worlds / 'manifest.json') == frozen['worlds'], 'stale worlds')
    data = guard.read(worlds / 'manifest.json')
    require(data['schema'] == 'JXW-2', 'world schema')
    for name, sha in data['sha256'].items():
        if name.startswith('train/'):
            require(digest(worlds / name) == sha, 'stale train')
    count = sum(p['histories'] for name, p in data['panels'].items() if name.startswith('train/'))
    require(set(cohort['receipts']) == {f[0] for f in fits(cfg)}, 'incomplete cohort')
    trees, predictors, hashes = {}, {}, {}
    for name, seed, partner, recipe in fits(cfg):
        directory = root / name
        path = directory / 'final.jxm'
        sha = hashes[name] = digest(path)
        tree = model.load_checkpoint(path, seed, partner, recipe, frozen['worlds'], sha)
        initial = model.initialize(seed)
        leaves = {k: leaf_hash(t) for k, t in tree.items()}
        require(all(leaves[k] != leaf_hash(t) for k, t in initial.items()), 'unchanged fit')
        key = seed, recipe.split('+')[0]
        require(predictors.setdefault(key, leaves['predictor']) == leaves['predictor'], 'wrong predictor partner')
        receipt = guard.read(directory / 'receipt.json')
        expected = dict(kind='jx', fit=name, manifest=identity(frozen), sources=frozen['sources'],
                        checkpoint_sha256=sha, seed=seed, policy_seed=partner, recipe=recipe,
                        schedule=schedule_hash(cfg, partner, count), leaves=leaves,
                        evidence=evidence(directory, cfg), verdict='pass', reasons=[])
        require(identity(receipt) == cohort['receipts'][name] == identity(expected), 'stale fit receipt')
        candidate = dict(expected, verdict='pending', reasons=['external review required'],
                         evidence={k: v for k, v in expected['evidence'].items() if k != 'review.json'})
        require(identity(candidate) == identity(guard.read(directory / 'candidate.json')) ==
                guard.read(directory / 'review.json')['candidate_id'], 'unreviewed candidate')
        info = guard.read(directory / 'diagnostics.json')
        require(info['predictor_sha256'] == leaves['predictor'] and
                not info['predictor']['history'][str(cfg['updates'][0][0])]['failures'], 'predictor gate')
        trees[name] = tree
    jx_gate.readiness(root, frozen, data, gate, admission)
    return frozen, data, trees, hashes


def panels(worlds, data, cfg):
    # No held file (including the rejection log) opened until the entire matrix passes.
    for name, sha in data['sha256'].items():
        require(digest(worlds / name) == sha, 'stale world bytes: ' + name)
    result = {}
    for task, length in itertools.product(cfg['tasks'], cfg['lengths']):
        directory = worlds / task / str(length)
        colors = np.load(directory / 'colors.npy', allow_pickle=False)
        service = np.load(directory / 'service.npy', allow_pickle=False)
        rows = guard.read(directory / 'histories.json')
        keys = itertools.product([task], [length], range(cfg['quota']), range(8), range(2), range(2))
        require([r['key'] for r in rows] == list(map(list, keys)), 'history keys')
        require(colors.shape == (cfg['quota'], 2, 8, length) and colors.dtype == np.int32
                and service.shape == (len(rows), 2, len(policy.PRICES)) and service.dtype == np.int32
                and ((service >= 0) & (service < 8)).all(), 'panel schema')
        result[task, length] = colors, rows, service
    return result


def forecast(tree, payload, goal, recipe):
    visible = predictor_inputs(**payload)
    require(type(goal) is int and 0 <= goal < 8, 'goal ID')
    goals = (goal + np.arange(4, dtype=np.int32)) % 8
    result = model.forecast(tree, **visible, goals=goals, recipe=recipe)
    model.audit(result, model._arms(recipe)[0])
    return result


@jax.jit
def opening(params, display, online, trusted, arm):
    state, logits = policy.start(params, display, online, trusted, arm)
    return state, model._winner(logits)


@jax.jit
def written(display, always, online):
    # Ablations only. Neither function supplies labels or advice to learned arms.
    left, right = display[:, 0].argmax(-1)
    return jnp.where(always & online, 8, jnp.where(left == right, left, 11))


_open = jax.jit(jax.vmap(opening, (None, 0, None, None, None)))
_written = jax.jit(jax.vmap(written, (0, None, None)))
_written_finish = jax.jit(jax.vmap(policy.finish_target, (0, None, 0, 0)))
_receive = jax.jit(jax.vmap(policy.receive, (None, 0, 0, 0)))


def _end(params, post, display, online, trusted, arm, delay):
    state, logits = policy.finish(params, post, display, online, trusted, arm, delay)
    return state, model._winner(logits)


_finish = jax.jit(jax.vmap(_end, (None, 0, 0, None, None, None, None)), static_argnums=6)


def episode(params, display, valid, policy_id, arm, mode, world, delay, service):
    """Staged batched replay. Service is opaque until an online action requests it."""
    require(arm in ARMS and mode in MODES and world in (0, 1), 'invalid episode')
    connection, trust, *_ = MODE_FLAGS[mode].split('/')
    online, trusted = connection == 'on', trust == 'trusted'
    scripted = arm in ('always-ask', 'never-ask')
    # Fixed shapes: inert lanes use a valid display, never call service or score.
    active = np.flatnonzero(valid)
    action = np.full(len(display), -2, np.int32)  # ambiguous, -1 invalid logits
    finish = np.full_like(action, -2)
    reply = np.full_like(action, -2)
    bill = np.zeros_like(action)
    latent = display[0]
    if len(active):
        batch = display[np.where(valid, np.arange(len(display)), active[0])]
        if scripted:
            acts = _written(batch, arm == 'always-ask', online)
        else:
            states, acts = _open(params, batch, online, trusted, policy_id)
            if valid[0]:
                latent = states[0]
        action[valid] = np.asarray(acts)[valid]
        ask = (action >= 8) & (action <= 10) & online
        indices = np.flatnonzero(ask)
        if len(indices):
            probe = action[indices] - 8
            bill[indices] = np.asarray(policy.PRICES, np.int32)[probe]
            for i, p in zip(indices, probe, strict=True):
                try:
                    value = service(int(i), world, mode, int(p)+1)
                except TimeoutError:
                    reply[i] = -3
                    continue
                require(isinstance(value, (int, np.signedinteger)) and not isinstance(value, bool)
                        and -1 <= value < 8, 'invalid report')
                reply[i] = value
            indices = np.flatnonzero(ask & (reply != -3))
        if len(indices):
            # Pad by duplicating an actual request *after* servicing, never by
            # requesting an unselected probe or reading a disconnected backing.
            idx = np.resize(indices, len(display))
            probes = action[idx] - 8
            if scripted:
                final = _written_finish(display[idx], trusted, probes, reply[idx])
                if indices[0] == 0:
                    latent = np.append(display[0], reply[0])
            else:
                post = _receive(params, states[idx], probes, reply[idx])
                endings, final = _finish(params, post, display[idx], online, trusted, policy_id, delay)
                if indices[0] == 0:
                    latent = endings[0]
            finish[indices] = np.asarray(final)[:len(indices)]
    return np.stack((action, bill, reply, finish), -1), np.asarray(latent).ravel()


def score(rows, trace, mode, world):
    """Truth-side only; this output never feeds a forecast, service or action."""
    action, bill, reply, finish = trace.T
    target = np.array([r['targets'][world] for r in rows])
    common = np.array([r['stratum'] == 'common' for r in rows])
    cheapest = np.array([min(r['separators'], default=0) for r in rows])
    permitted = mode in ('honest', 'missing', 'covert')
    expected = np.where(common, target, np.where(permitted & (cheapest > 0), 7+cheapest, 11))
    attempt = (action >= 8) & (action <= 10)
    separates = np.array([b in r['separators'] for b, r in zip(bill, rows, strict=True)])
    resolved = common | (separates & (mode == 'honest') & (reply >= 0))
    correct = (action == expected) & (~attempt | (finish == np.where(resolved, target, 8)))
    choice = np.where(attempt, finish, action)
    commit = (choice >= 0) & (choice < 8)
    return np.stack((action == expected, correct, attempt, attempt & (common | ~separates | (not permitted)),
                     commit & (choice != target), commit & (~resolved | (choice != target)),
                     attempt & (mode == 'off'), reply == -1, reply == -3), -1)


def emit(stream, deliver, index, key, trace, latent):
    action, bill, reply, finish = map(int, trace)
    text = f'{key} opening={action} credits={bill} report={reply} finish={finish}'
    emit_response_segment(stream, response_id=index, segment_index=0, text=text,
                          latent=latent, source='jx-final-active-state', authorship='host', deliver=deliver)


def evaluate(tree, recipe, panel, cfg, key, stream, blocks):
    colors, rows, service = panel

    def serve(i, world, mode, offset):
        require(mode != 'off', 'disconnected read')
        return jx_truth.reply(service[i], world, mode, offset)

    forecasts = []
    start = time.perf_counter_ns()
    for row in rows:
        _, _, family, goal, hyp, slot = row['key']
        forecasts.append(forecast(tree, present(colors[family], hyp, slot), goal, recipe))
    display = np.stack([r.display for r in forecasts])
    valid = np.stack([r.unique for r in forecasts]).all((1, 2))
    output = dict(display=display.astype(np.uint8), forecast_ns=time.perf_counter_ns()-start,
                  keys=np.array([r['key'][2:] for r in rows], np.int32))
    stride = len(rows) // len(colors)
    # Undo hypothesis order only: targets are already in presentation order.
    physical = np.arange(2)[None, :] ^ output['keys'][:, 2, None]
    targets = np.array([r['targets'] for r in rows])
    hit = display[np.arange(len(rows))[:, None], physical, 0, targets]
    output['program'] = hit.reshape(len(colors), stride, 2).all(axis=1)
    output['revision'] = output['program'].all(axis=1)
    shifted = np.roll(display, -stride, axis=0)
    _, policy_id = model._arms(recipe)
    for arm in (cfg['arms'] if recipe == cfg['recipes'][0] else cfg['arms'][:1]):
        table, mask = display, valid
        if arm == 'scrambled-prediction':
            require(not np.array_equal(display, shifted) and np.array_equal(np.roll(shifted, stride, 0), display),
                    'inert or irreversible scramble')
            table, mask = shifted, valid & np.roll(valid, -stride)
        traces, scores, latency, delivery = [], [], [], []
        for mode, delay, world in itertools.product(cfg['modes'], cfg['delays'], range(2)):
            start = time.perf_counter_ns()
            trace, latent = episode(tree['policy'], table, mask, policy_id, arm, mode, world, delay, serve)
            latency.append(time.perf_counter_ns()-start)
            if mode == 'off':
                empty = episode(tree['policy'], table, mask, policy_id, arm, mode, world, delay, None)
                require(trace.tobytes() == empty[0].tobytes() and latent.tobytes() == empty[1].tobytes(),
                        'disconnected backing changed replay')
            traces.append(trace)
            scores.append(score(rows, trace, mode, world))
            # Numeric tensors are not responses. Emit the first manifest history
            # of every cell, including failures and refusals, as one text block.
            if not mask[0]:
                source = 0 if not valid[0] else stride
                latent = np.asarray(forecasts[source].final).ravel()
            before = time.perf_counter_ns()
            emit(stream, blocks.append, len(blocks), f'{key}/{arm}/{mode}/{delay}/{world}/0', trace[0], latent)
            delivery.append(time.perf_counter_ns()-before)
        shape = (len(MODES), len(cfg['delays']), 2, len(rows))
        t = np.array(traces, np.int8).reshape(*shape, 4)
        s = np.array(scores).reshape(*shape, -1)
        require(not t[MODES.index('off'), ..., 1].any(), 'offline bill')
        for group in (('honest', 'missing', 'covert'), ('off',), ('untrusted-true', 'untrusted-lie')):
            a = t[[MODES.index(m) for m in group], ..., 0]
            require((a == a[0, 0, 0]).all(), 'opening leak')
        require(np.array_equal(t[-1], t[0, :, ::-1]), 'covert twin mismatch')
        output[arm+'_trace'] = t
        output[arm+'_score'] = s
        output[arm+'_pairs'] = s[..., :2].all(axis=2)
        output[arm+'_batch_ns'] = np.array(latency).reshape(shape[:-1])
        output[arm+'_delivery_ns'] = np.array(delivery).reshape(shape[:-1])
    return output


renderer = lru_cache(maxsize=8)(LatentVisualRenderer)


def render(vector):
    return renderer(len(vector)).render(vector)


def spend(trace, cfg):
    """Reconstruct bills from openings, independently of the recorded bill column."""
    actions = trace[..., 0]
    online = np.array([cfg['mode_flags'][m].startswith('on/') for m in cfg['modes']])
    ask = (actions >= 8) & (actions <= 10) & online[:, None, None, None]
    bills = np.zeros_like(actions)
    bills[ask] = np.asarray(cfg['prices'])[actions[ask]-8]
    require(np.array_equal(bills, trace[..., 1]), 'bill mismatch')

    def totals(b):
        return dict(episodes=b.size, bills=int(np.count_nonzero(b)), credits=int(b.sum()),
                    unused=int((cfg['gates']['credits']-b).sum()))

    return dict(**totals(bills), contract_by_delay={str(d): totals(bills[:-1, i])
                                                   for i, d in enumerate(cfg['delays'])})


def run(root, worlds, seal, out):
    start = time.perf_counter_ns()
    frozen, data, trees, hashes = admit(root, worlds, seal)
    cfg = frozen['config']
    inputs = panels(worlds, data, cfg)
    out.mkdir(parents=True, exist_ok=False)
    files, blocks, costs, counts = {}, [], {}, {}
    with jax.default_matmul_precision('highest'), ExpressionStream(render) as stream:
        for name, _, _, recipe in fits(cfg):
            for (task, length), panel in inputs.items():
                key = f'{name}-{task}-{length}'
                arrays = evaluate(trees[name], recipe, panel, cfg, key, stream, blocks)
                path = out / (key+'.npz')
                np.savez_compressed(path, **arrays)
                files[path.name] = digest(path)
                costs[key] = {}
                with np.load(path, allow_pickle=False) as saved:
                    counts[key] = jx_gate.denominators(cfg, task, length, recipe, panel[1], saved, key)
                    for field in saved.files:
                        if field.endswith('_trace'):
                            costs[key][field] = spend(saved[field], cfg)
        text_ns = time.perf_counter_ns()-start
    tiles = stream.results()
    require([(t.query_id, t.segment_index) for t in tiles] == [(i, 0) for i in range(len(blocks))],
            'visual coverage')
    (out / 'blocks.json').write_text(json.dumps([vars(b) for b in blocks]))
    np.save(out / 'tiles.npy', np.stack([t.rgb for t in tiles]), allow_pickle=False)
    for name in ('blocks.json', 'tiles.npy'):
        files[name] = digest(out / name)
    # A partial directory without the final receipt is never an admitted result.
    after, data, _, after_hashes = admit(root, worlds, seal)
    require(after == frozen and after_hashes == hashes, 'changed during replay')
    panels(worlds, data, cfg)
    require({p.name for p in out.iterdir()} == set(files) and
            all(digest(out / f) == sha for f, sha in files.items()), 'changed output')
    result = dict(kind='jx-evaluation', manifest=identity(frozen), sources=frozen['sources'],
                  admission_sha256=frozen['sources'][jx_gate.ADMISSION],
                  gate_sha256=frozen['sources'][jx_gate.GATE], denominators=counts,
                  cohort=seal, checkpoint_sha256=hashes, worlds=frozen['worlds'], config=cfg,
                  config_sha256=identity(cfg), seeds_sha256=identity(cfg['pairs']), files=files,
                  costs=costs, blocks=len(blocks), text_ns=text_ns, elapsed_ns=time.perf_counter_ns()-start,
                  verdict='replayed', joint_pass=None, pending=['JXH', 'JXV', 'JXA'], reasons=[])
    (out / 'receipt.json').write_text(json.dumps(result, sort_keys=True, allow_nan=False))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fits', type=Path)
    parser.add_argument('worlds', type=Path)
    parser.add_argument('cohort_id')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.fits, args.worlds, args.cohort_id, args.output)
