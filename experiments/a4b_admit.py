"""A4GATE: pinned train-only CPU dry pass. No optimizer, updates or replay.

Set A4B_GRANITE to the parent of both seal directories, JEPA_PLAY_MAIN to
checkout with archives/reviews. Run pinned to one CPU with single-thread BLAS:
python -m experiments.a4b_admit --pin REVIEWED_ADMISSION_SHA256 --out NEW_FILE
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from time import process_time

from jepa_play.a4b_gate import admit, checked, passes, projection


def dry_pass(pin):
    start = process_time()
    gate, admission = admit('dry', pin=pin)
    fit = admission['fit']
    if (len(os.sched_getaffinity(0)) != fit['cores'] or os.getenv('JAX_PLATFORMS') != 'cpu'
            or any(os.getenv(k) != str(fit['cores']) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'))):
        raise ValueError('pin CPU and set JAX_PLATFORMS, OPENBLAS_NUM_THREADS, OMP_NUM_THREADS')
    import jax
    import numpy as np
    from io import BytesIO
    from jepa_play import a4b_policy as p
    from jepa_play.a4b_caller import flags

    jax.config.update('jax_default_matmul_precision', fit['precision'])
    base = Path(os.environ['A4B_GRANITE']) / gate['panels']['register']['seal']

    def train(name):
        key = 'train/' + name + '.npy'
        return np.load(BytesIO(checked(base / key, gate['inputs']['register'][key])), allow_pickle=False)

    scores, truth = train('scores'), train('truth')
    targets = np.asarray(jax.jit(jax.vmap(p.opening_targets, (0, None, None)))(scores, True, True))
    different = int(np.any(targets[:, p.P] != targets[:, p.S], axis=1).sum())
    identities = {}
    for seed in fit['seeds']:
        params, draws = p.initialize(seed), p.schedule(seed)
        identities[str(seed)] = dict(values=sum(a.size for a in params),
                                     sha256=sha256(b''.join(np.asarray(a).tobytes() for a in params)).hexdigest(),
                                     sampler_sha256={k: sha256(v.tobytes()).hexdigest()
                                                     for k, v in draws._asdict().items()})
    if identities != fit['identities'] or list(p.ARMS) != fit['arms']:
        raise ValueError('init/sampler/arms mismatch')
    public = np.array([flags(m) for m in fit['modes']])
    grad = jax.jit(jax.value_and_grad(p.objective, has_aux=True))

    def step(i, arm):
        history, world, mode, probe = (a[i] for a in draws)
        online, trusted = public[mode].T
        reply = np.full_like(probe, -1)
        active = online & (mode != fit['modes'].index('missing'))
        source = np.where(mode == fit['modes'].index('untrusted-lie'), 1-world, world)
        reply[active] = truth[history[active], source[active], 1+probe[active]]
        result = grad(params, scores[history], online, trusted, probe, reply, arm)
        if not all(np.isfinite(np.asarray(v)).all() for v in jax.tree.leaves(result)):
            raise ValueError('nonfinite dry loss or gradient')

    step(0, p.P)  # charge compilation once; same dynamic-arm executable
    setup = process_time() - start
    samples = {}
    for index, arm in enumerate(fit['arms']):
        before = process_time()
        for i in range(fit['dry_batches']):
            step(i, index)
        samples[arm] = (process_time() - before) / fit['dry_batches']
    receipt = dict(admission_sha256=pin, split=fit['split'], updates=0, finite=True,
                   identities=identities, different_targets=different, setup_cpu_seconds=setup,
                   seconds_per_batch=samples, timing_seed=seed, batches_per_arm=fit['dry_batches'])
    receipt['projected_cpu_hours'] = projection(fit, receipt)
    receipt['per_fit_cpu_seconds'] = receipt['projected_cpu_hours'] * 3600 / (len(fit['arms']) * len(fit['seeds']))
    return receipt, gate['groups']['G7']['rules']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pin', required=True)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    receipt, rules = dry_pass(args.pin)
    with args.out.open('x') as out:
        json.dump(receipt, out, indent=2, allow_nan=False)
        out.write('\n')
    print('receipt SHA-256', sha256(args.out.read_bytes()).hexdigest(),
          'projected process CPU hours', receipt['projected_cpu_hours'])
    if not passes(rules['cpu_hours'], receipt['projected_cpu_hours']):
        raise SystemExit('over cap: seek resources, never shrink cohort')
    if not passes(rules['different_targets'], receipt['different_targets']):
        raise SystemExit('no identifiable contrast')


if __name__ == '__main__':
    main()
