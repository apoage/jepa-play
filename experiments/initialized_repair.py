"""Round 188. Run initialization before training. Score against a paired fresh reference."""
from pathlib import Path
import argparse
import json
import jax
import jax.numpy as jnp
import numpy as np
import optax
from experiments import route_recovery as base, route_sensor as model
from experiments.exchange_fit import load_operator as load


def refine(op, key, initial, z, target, pair, sensor, *, objective=model.loss):
    opt = optax.adam(.01)
    _, sample_key = jax.random.split(key)
    def update(carry, subkey):
        p, state = carry
        ids = jax.random.randint(subkey, (64,), 0, len(z))
        value, grad = jax.value_and_grad(objective)(p, op, z[ids], target[ids], pair[ids], sensor[ids])
        delta, state = opt.update(grad, state)
        return (optax.apply_updates(p, delta), state), value
    (p, _), losses = jax.lax.scan(update, (initial, opt.init(initial)), jax.random.split(sample_key, 2000))
    return p, losses


def fit(root, out):
    initial = load(root/'init.npz')
    out.mkdir(exist_ok=False, parents=True)
    train = jax.jit(refine)
    perm = np.random.default_rng(950001).permutation(512)
    for seed in range(11,14):
        op = load(root/'ops'/f'jepa-{seed}.npz')
        z, target, pair, sensor = model.examples(op)
        for arm, obs in [('refined', sensor), ('shuffle', sensor[perm])]:
            p, losses = train(op, jax.random.PRNGKey(seed), initial, z, target, pair, obs)
            if sum(v.size for v in p.values()) != 65 or not all(
                    np.isfinite(v).all() for v in (*p.values(), losses)):
                raise ValueError('invalid fit')
            np.savez(out/f'{arm}-{seed}.npz', losses=losses, **p)
            print(arm, seed, float(losses[-1]), flush=True)


def pointers(tape, source, other, event, which):
    b, _, n = source.shape
    errors = np.zeros(b, bool)
    for tick, c in enumerate(tape.T):
        active = np.flatnonzero(c>0)
        if not len(active):
            continue
        x, y = np.divmod(c[active]-1,n)
        actual = np.tile(np.arange(n), (len(active),1))
        if tick == 0 and event == 2:
            rest = np.stack([np.delete(np.arange(n),[i,j]) for i,j in zip(x,y,strict=True)])
            x, y = (x,y)[which], rest[np.arange(len(active)),other[active]]
        if tick or event != 1:
            r = np.arange(len(active))
            actual[r,x], actual[r,y] = y,x
        errors[active] |= (actual!=source[active,tick]).any(axis=1)
    return int((~errors).sum())


def inputs(bank, n, dev, *, offset=958000):
    b = 16 if dev else 256
    def rng(seed):
        return np.random.default_rng(11 if dev else seed+n)
    shift = rng(offset+600).integers(1,n,size=b,dtype=np.int32)
    goal = (np.arange(n,dtype=np.int32)+shift[:,None])%n
    other = rng(offset+800).integers(n-2,size=b,dtype=np.int32)
    noise = rng(offset+700).normal(0,.02,(n+3,b,2,8)).astype('f4')
    x = rng(offset+500).standard_normal((b,n,32)).astype('f4')
    x /= np.linalg.norm(x,axis=-1,keepdims=True)
    gen = rng(offset+500)
    tags = np.stack([gen.choice(32,n,replace=False) for _ in range(b)])
    return goal, other, noise, tags, {'gaussian':x, 'names':bank[tags]}


def run(root, out, dev, stage):
    execute = jax.jit(base.rollout)
    out.mkdir(exist_ok=False, parents=True)
    which = 0 if dev else 1
    bank = np.load(root/'bank.npy', allow_pickle=False)
    direct = None if stage=='controls' else load(root/'init.npz')
    summary = {}
    raw = {}
    for n in (5,8):
        goal, other, noise, tags, domains = inputs(bank,n,dev)
        raw[f'goal-{n}'],raw[f'other-{n}'],raw[f'ids-{n}'] = goal,other,tags
        for seed in (11,12,13):
            op = load(root/'ops'/f'jepa-{seed}.npz')
            head = load(root/'heads'/f'head-{seed}.npz')
            w = load(root/'undo'/f'learned-{seed}.npz')['w']
            random = model.init(jax.random.split(jax.random.PRNGKey(seed))[0])
            arms = [('binary',random,2)]
            if stage=='after':
                arms.extend((arm,load(root/'out/fit'/f'{arm}-{seed}.npz'),0) for arm in ('refined','shuffle'))
            elif stage=='before':
                arms.append(('direct',direct,0))
            else:
                arms.extend([('initial',random,0),('nearest',random,1),
                             ('standard',load(root/'fit'/f'learned-{seed}.npz'),0)])
            for domain, vec in domains.items():
                key = f'{n}-{seed}-{domain}'
                first = None
                summary[key] = {}
                for event, case in enumerate(('clean','miss','redirect')):
                    scores = {}
                    for arm, p, mode in arms:
                        result = execute(op,head,p,w,vec,goal,noise,other,event,which,mode)
                        tape, flags, source, collisions, finite = map(np.asarray,result)
                        if not finite.all() or (tape[:,0]<=0).any():
                            raise ValueError('nonfinite or missing first attempt')
                        if first is None:
                            first = tape[:,0]
                        np.testing.assert_array_equal(tape[:,0],first)
                        if arm=='binary':
                            baseline = tape
                        a = base.grade(tape,flags,goal,other,event,which)
                        a['collision'] = int(collisions.any(axis=1).sum())
                        a['different'] = int((tape!=baseline).any(axis=1).sum())
                        a['exact'] = pointers(tape,source,other,event,which)
                        scores[arm] = a
                        for kind, array in [('tape',tape),('flags',flags),('source',source)]:
                            raw[f'{key}-{case}-{arm}-{kind}'] = array
                    summary[key][case] = scores
    np.savez_compressed(out/'raw.npz', **raw)
    (out/'scores.json').write_text(json.dumps(summary,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['controls','before','after','fit'])
    parser.add_argument('--dev', action='store_true')
    args = parser.parse_args()
    if jax.default_backend()!='gpu' or len(jax.devices())!=1:
        raise RuntimeError('one leased GPU required')
    with jax.default_matmul_precision('highest'):
        if args.stage=='fit':
            assert not args.dev and Path('out/before/scores.json').is_file()
            fit(Path('.'),Path('out/fit'))
        else:
            run(Path('.'),Path('out')/(args.stage+('-dev' if args.dev else '')),args.dev,args.stage)
