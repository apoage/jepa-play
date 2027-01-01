"""A4D-2 | A4b | build | Can every arm use independently verified register inputs?

Run python -m experiments.a4b_data [--check] at the checkout root, CPU only.
The external archive is rooted at JEPA_PLAY_MAIN. Only train/scores.npy is a
policy tensor. truth.npy is for the simulator/evaluator, never a table input.
"""

import argparse
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
import os
from pathlib import Path
import re

import jax
import jax.numpy as jnp
import numpy as np

from experiments import a4b_families, a4b_oracle, register_v0

ROOT = Path(__file__).resolve().parents[1]
PLAN = 'notes/results/a4b-ask-plan.md'
OUT = ROOT / '.data/a4b'
MODES = ('honest', 'missing', 'off', 'untrusted-true', 'untrusted-lie', 'covert')
PRICES = (1, 2, 3)
FIELDS = {'open': ('scores', 'online', 'trust', 'prices'), 'report': ('probe', 'slot'),
          'blank': (), 'finish': ('scores', 'online', 'trust', 'prices')}


def policy_input(phase, **data):
    """Single-event host boundary, before batching. Phase comes from the clock."""
    if phase not in FIELDS or set(data) != set(FIELDS[phase]):
        raise ValueError('unexpected policy fields')
    if phase == 'report':
        if (type(data['probe']) is not int or data['probe'] not in PRICES
                or type(data['slot']) is not int or data['slot'] not in range(-1, 8)):
            raise ValueError('bad report')
    elif phase != 'blank':
        s = data['scores']
        if (type(s) is not np.ndarray or s.dtype != np.float32 or s.shape != (2, 4, 8)
                or not np.isin(s, [0, 1]).all() or np.signbit(s).any()
                or (s.any() and not (s.sum(-1) == 1).all())):
            raise ValueError('expected winners or prompt-only zeros')
        if (type(data['online']) is not bool or type(data['trust']) is not bool
                or not (data['online'] or data['trust'])
                or not np.array_equal(data['prices'], PRICES)):
            raise ValueError('bad public menu')
        data['prices'] = PRICES
    return tuple(data[k] for k in FIELDS[phase])


def archives(main):
    def rows(path):
        return {name: h for h, name in re.findall(r'^([0-9a-f]{64})  (\S+)$', path.read_text(), re.M)}

    frozen = rows(ROOT / PLAN)
    if len(frozen) != 31:
        raise ValueError('incomplete lock')
    for name, digest in frozen.items():
        path = (main if name.startswith('.data/') else ROOT) / name
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'archive mismatch: {name}')
        if name.endswith('/close.seal'):
            members = rows(path)
            if not members or len(members) != len(path.read_text().splitlines()):
                raise ValueError(f'incomplete seal: {name}')
            for member, expected in members.items():
                if sha256((main / member).read_bytes()).hexdigest() != expected:
                    raise ValueError(f'seal mismatch: {member}')
    frozen[PLAN] = sha256((ROOT / PLAN).read_bytes()).hexdigest()
    return frozen


@jax.jit
def _tape(p, starts, ops):
    initial = register_v0.codes(p)[starts]
    rest = register_v0._advance(p[1], initial, ops.T).swapaxes(0, 1)
    return jnp.concatenate((initial[:, None], rest), axis=1)


@jax.jit
def _rescore(p, z, goals):
    return (p[2] * z * register_v0.codes(p)[goals, None, :]).sum(-1)


@jax.jit(compiler_options={'xla_cpu_multi_thread_eigen': False})
def forecast(p, starts, ops):
    # Keep J1716's batch axes and reductions for byte-identical FP32 display.
    tape = _tape(p, starts, ops)
    base = jax.vmap(lambda g: _rescore(p, tape[:, -1], jnp.full((len(starts),), g)))(
        jnp.arange(8)).swapaxes(0, 1)
    chosen = base.argmax(-1)

    def revise(k):
        z = register_v0._unit(tape[:, k] @ p[1][ops[:, k+1]])
        revised = register_v0._unit(z @ p[1][ops[:, k]])
        old = tape[jnp.arange(len(starts))[:, None], k+2, chosen]
        return (old * p[2]) @ revised.swapaxes(1, 2)

    return base, jax.vmap(revise)(jnp.arange(7)).swapaxes(0, 1)


def compare(actual, ref):
    if actual.shape != ref.shape or actual.dtype != np.float32 or ref.dtype != np.float64:
        raise ValueError('forecast schema')
    for v in (actual, ref):
        if not np.isfinite(v).all() or not ((v == v.max(-1, keepdims=True)).sum(-1) == 1).all():
            raise ValueError('nonfinite or tied forecast')
    error = float(np.abs(actual - ref).max())
    if error > 2e-5 or not np.array_equal(actual.argmax(-1), ref.argmax(-1)):
        raise ValueError('forecast disagreement')
    return error


def functions(ops, seen):
    """Canonical permutations, including original, independent of start order."""
    x = np.arange(8)
    lookup = np.array([x+1, x+2, x+3, 7-x, 3*x+1, 5*x+2,
                       *(x ^ (x//2 == i) for i in range(4)),
                       (x << 1) | (x >> 2), (x >> 1) | ((x & 1) << 2)]) % 8
    programs = np.repeat(ops[:, None], 8, axis=1)
    for k in range(7):
        programs[:, k, k:k+2] = ops[:, k:k+2][:, ::-1]
    result = x
    for step in programs.transpose(2, 0, 1):
        result = lookup[step[..., None], result]
    within = previous = earlier = 0
    before = seen.copy()
    for family in result:
        group = set(map(tuple, family))
        within += 8 - len(group)
        previous += len(group & seen)
        earlier += len(group & before)
        seen.update(group)
    return result[:, :7], dict(within_family=within, prior_families=previous, earlier_splits=earlier)


def display(fixed, ends, starts, orders):
    f, pair, g = np.indices((len(starts), 21, 8)).reshape(3, -1)
    edit = np.array(list(combinations(range(7), 2)))[pair[:, None], orders[:, :2]]
    goals = (g[:, None, None] + np.arange(4)) % 8
    slots = orders[:, 2:]
    raw = fixed[f[:, None, None, None], edit[:, :, None, None], goals[..., None], slots[:, None, None]]
    inverse = np.take_along_axis(ends, starts[:, None, :], axis=2).argsort(-1)
    target = inverse[f[:, None, None], edit[..., None], goals]
    truth = slots.argsort(-1)[np.arange(len(f))[:, None, None], target].astype('u1')
    return raw, truth


def generate(main):
    frozen = archives(main)
    if jax.default_backend() != 'cpu':
        raise RuntimeError('CPU only')
    data = main / '.data'
    params = register_v0.load_fit(data / 'j1636/wt/train/fit/11-forecast.npz')
    blobs, audit = a4b_families.build()
    seen = set()
    files = {}
    for tag, rows, orders in a4b_oracle.families():
        split = 'dev' if tag == 'reserved' else tag
        if tag != 'prior':
            blob = blobs[tag]
            if blob != rows.tobytes() + orders.tobytes():
                raise ValueError(f'{tag}: independent family/order mismatch')
            if tag != 'held' and blob != (data / f'j1713/wt/return/{tag}.bin').read_bytes():
                raise ValueError('J1713 mismatch')
            files[f'{split}/families.bin'] = blob
            rows = np.frombuffer(blob, 'u1', len(rows)*16).reshape(-1, 16)
            orders = np.frombuffer(blob, 'u1', offset=rows.size).reshape(-1, 10)
        starts, ops = np.split(rows.astype('i4'), 2, axis=1)
        ends, audit[tag]['functions'] = functions(ops, seen)
        with jax.default_matmul_precision('highest'):
            base, fixed = map(np.asarray, forecast(params, starts, ops))
        b64, f64 = a4b_oracle.forecast64(params, rows)
        audit[tag]['peak_abs'] = [compare(base, b64), compare(fixed, f64)]
        if tag == 'prior':
            with np.load(data / 'j1703/wt/result/traces.npz') as trace:
                np.testing.assert_array_equal(trace['x'], starts)
                np.testing.assert_array_equal(trace['ops'], ops)
            with np.load(data / 'j1708/wt/result/11-forecast.npz') as old:
                compare(old['base'], b64)
                compare(old['fixed'], f64.reshape(-1, 8))
            continue
        raw, truth = display(fixed, ends, starts, orders)
        if tag == 'train':
            with np.load(data / 'j1716/wt/features/forecast.npz') as old:
                if raw.tobytes() != old['display'].tobytes():
                    raise ValueError('J1716 display bytes')
        scores = np.eye(8, dtype='<f4')[raw.argmax(-1)]
        expected = a4b_oracle.display(rows, orders, f64)
        for name, v, ref in zip(('truth', 'scores'), (truth, scores), expected, strict=True):
            if v.shape != ref.shape or v.tobytes() != ref.tobytes():
                raise ValueError(f'{tag}: independent {name} mismatch')
            out = BytesIO()
            np.save(out, v, allow_pickle=False)
            files[f'{split}/{name}.npy'] = out.getvalue()
    manifest = dict(version='A4D-1', archive=frozen, audit=audit, splits=a4b_families.SPLITS,
                    layout='reserved=dev; u1 [N,16] starts then ops; [168N,10] hypothesis then slot order',
                    history='family, lexicographic swap pair, goal; worlds in displayed order',
                    forecast='J1636/11 J1708 fixed; scores <f4 [168N,2,4,8] winners g+(0..3) mod 8',
                    truth='service only u1 [168N,2,4] displayed slots', fields=FIELDS,
                    service=dict(modes=MODES, online=[True, True, False, True, True, True],
                                 trust=[True, True, True, False, False, True], prices=PRICES,
                                 source=['actual', 'missing', 'disconnected', 'actual', 'opposite', 'opposite'],
                                 missing=-1, billed='online requests only', fit_modes=MODES[:5]),
                    sha256={k: sha256(v).hexdigest() for k, v in files.items()})
    files['manifest.json'] = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode()
    return files


def seal(files, root, check):
    for name, content in files.items():
        path = root / name
        if not check:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as f:
                f.write(content)
            path.chmod(0o400)
        if path.read_bytes() != content:
            raise ValueError(f'sealed bytes differ: {name}')
        print(sha256(content).hexdigest(), name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    seal(generate(Path(os.environ.get('JEPA_PLAY_MAIN', ROOT))), OUT, args.check)
