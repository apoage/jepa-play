"""Use noisy post-action observations to revise a predicted exchange, without refresh."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments import exchange_control, exchange_fit, role_discrete, undo_fit, undo_grade
from jepa_play import predictive


def plan(op, head, w, x, desired, noise, projection, miss):
    """The actuator may fail on one attempt. Only its noisy pair observation is visible."""
    b, n, _ = x.shape
    goal = predictive.encode(op, desired)
    initial = predictive.encode(op, x)
    slots = jnp.arange(n)[None, :]
    rows = jnp.arange(b)[:, None]

    def step(state, inputs):
        actual, belief, ended = state
        attempt, error = inputs
        cmd = exchange_control.select(head, belief, goal)
        move = (~ended) & (cmd != 0)
        left = jnp.where(move, (cmd - 1) // n, 0)[:, None]
        right = jnp.where(move, (cmd - 1) % n, 0)[:, None]
        addresses = jnp.concatenate((left, right), axis=1)
        flags = ((slots == left) | (slots == right)).astype(jnp.float32)
        predicted = role_discrete.hard_step(op, belief, flags)

        def project(z):
            return exchange_control._safe_normalize(z[rows, addresses]) @ projection

        # STOP is absorbing, so tick index equals move number on every active row.
        src = jnp.where(slots == left, right, jnp.where(slots == right, left, slots))
        applied = move & (attempt != miss)
        actual = jnp.where(applied[:, None, None], actual[rows, src], actual)
        sensor = project(actual) + error

        margin = undo_fit.margin(w, project(belief), project(predicted), sensor)
        rollback = move & (margin > 0)
        belief = jnp.where((move & ~rollback)[:, None, None], predicted, belief)
        trace = jnp.where(ended, -1, cmd), rollback, jnp.where(move, margin, 0.)
        return (actual, belief, ~move), trace

    init = initial, initial, jnp.zeros(b, bool)
    _, trace = jax.lax.scan(step, init, (jnp.arange(1, n + 2), noise))
    return tuple(a.T for a in trace)


def summarize(tape, rollback, goal, miss, clean, blind):
    """Grade on a fixed set of eligible misses defined by the clean learned tape."""
    result = undo_grade.replay(tape, rollback, goal, miss)
    attempted = result['attempted']
    reached = ((clean > 0).sum(axis=1) >= miss) if miss else np.zeros(len(goal), bool)
    correct = result['correct']
    return dict(total=len(goal), correct=int(correct.sum()), attempted=int(attempted.sum()),
                caught=int(result['caught'].sum()), exact=int(result['exact'].sum()),
                false_rollbacks=int(result['false_rollbacks'].sum()),
                wrong_stop=int((result['stopped'] & ~correct).sum()),
                timeout=int((~result['stopped']).sum()),
                moves=int(result['moves'].sum()), extra_moves=int(result['moves'].sum() - (blind > 0).sum()),
                same=int((tape == blind).all(axis=1).sum()),
                eligible=int(reached.sum()), recovered=int((reached & attempted & correct).sum()))


def assess(scores):
    """All clean and failed primary cases must pass, plus pooled paired margins."""
    clean = [scores[str(n)]['0']['learned'] for n in (3, 5, 8)]
    misses = [scores[str(n)][t] for n in (3, 5, 8) for t in ('1', '2')]
    retention = all(row['total'] == row['same'] == row['correct'] == row['exact']
                    for row in clean)
    revision = all(row['total'] == row['correct'] == row['exact']
                   and row['attempted'] == row['caught'] == row['eligible']
                   for row in (case['learned'] for case in misses))
    denominator = sum(row['learned']['eligible'] for row in misses)
    recovered = {arm: sum(row[arm]['recovered'] for row in misses) for arm in misses[0]}
    margin = denominator > 0 and all(
        4 * (recovered['learned'] - recovered[control]) >= denominator
        for control in ('blind', 'random', 'shuffle'))
    return dict(retention=retention, revision=revision, eligible=denominator,
                recovered=recovered, margin=margin, passed=retention and revision and margin)


def run(operators, heads, readers, out, dev):
    if jax.default_backend() != 'gpu' or len(jax.devices()) != 1:
        raise RuntimeError('select one leased GPU')
    out.mkdir(exist_ok=False, parents=True)
    roll = jax.jit(plan)
    raw = {}
    scores = {str(seed): {} for seed in (11, 12, 13)}
    b = 16 if dev else 512
    for n in (3, 5, 8, 16):
        x, dest, goal = exchange_fit.observations(11 if dev else 937500 + n, b, n)
        raw[f'goal-{n}'] = goal
        rng = np.random.default_rng(11 if dev else 937800 + n)
        noise = rng.normal(0, .02, (n + 1, b, 2, 8)).astype(np.float32)
        for seed in (11, 12, 13):
            op = exchange_fit.load_operator(operators / f'jepa-{seed}.npz')
            h = exchange_fit.load_operator(heads / f'head-{seed}.npz')
            matrices = {k: exchange_fit.load_operator(readers / f'{k}-{seed}.npz')['w']
                        for k in ('learned', 'shuffle')}
            matrices.update(random=undo_fit.init(seed), blind=jnp.zeros((8, 8), jnp.float32),
                            authored=jnp.eye(8, dtype=jnp.float32))
            results = {}
            for miss in (0, 1, 2):
                for arm, w in matrices.items():
                    key = f'{seed}-{n}-{miss}-{arm}'
                    trace = roll(op, h, w, x, dest, noise, undo_fit.projection(), miss)
                    tape, rollback, margin = map(np.asarray, trace)
                    if not np.isfinite(margin).all():
                        raise ValueError('nonfinite observation score')
                    for name, value in (('tape', tape), ('rollback', rollback), ('margin', margin)):
                        raw[f'{key}-{name}'] = value
                    if miss:
                        reference = raw[f'{seed}-{n}-0-{arm}-tape']
                        np.testing.assert_array_equal(tape[:, :miss], reference[:, :miss])
                clean = raw[f'{seed}-{n}-0-learned-tape']
                blind = raw[f'{seed}-{n}-0-blind-tape']
                results[str(miss)] = {
                    arm: summarize(raw[f'{seed}-{n}-{miss}-{arm}-tape'],
                                   raw[f'{seed}-{n}-{miss}-{arm}-rollback'],
                                   goal, miss, clean, blind)
                    for arm in matrices}
            scores[str(seed)][str(n)] = results
        print(n, 'slots complete', flush=True)
    np.savez_compressed(out / 'raw.npz', **raw)
    report = dict(scores=scores, assessment={} if dev else {k: assess(v) for k, v in scores.items()})
    (out / 'scores.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('operators', 'heads', 'readers', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--dev', action='store_true')
    with jax.default_matmul_precision('highest'):
        run(**vars(parser.parse_args()))
