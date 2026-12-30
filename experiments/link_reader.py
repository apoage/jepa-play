"""One learned binding transition. The caller supplies records and the initial query only."""
import jax
import jax.numpy as j
import numpy as np
from jepa_play import predictive
from jepa_play.sigreg import sigreg
import optax

ARMS=('predictive','row','policy','shuffled')
FOLLOW, ANSWER, ABSTAIN = range(3)


def init(key):
    enc, diag, w, v = jax.random.split(key,4)
    gl = jax.nn.initializers.glorot_uniform()
    p = predictive.initial_target(predictive.init(enc))
    return dict(p, diag=.1*jax.random.normal(diag,(32,)), w=gl(w,(3,16)),
                bias=j.zeros(16), v=gl(v,(16,3)), offset=j.zeros(3))


def select(p, keys, terminal, state, relative=False):
    if relative:
        def scale(x):
            y=x*j.exp(p['diag'])
            return y/j.maximum(1e-8,j.linalg.norm(y,axis=-1,keepdims=True))
        score = j.einsum('bnd,bd->bn',scale(keys),scale(state))*j.sqrt(32.)
    else:
        score = j.einsum('bnd,bd->bn',keys,state*p['diag']) / j.sqrt(32.)
    top, idx = jax.lax.top_k(score,2)
    a = jax.nn.softmax(score)
    kind = (a*terminal).sum(1,keepdims=True)
    if relative:
        top = top-j.sqrt(32.)
    features = j.concatenate((top,kind),axis=1)
    logits = j.tanh(features @ p['w'] + p['bias']) @ p['v'] + p['offset']
    return score, a, idx[:,0], logits


def rollout(p, keys, values, terminal, query, cut=False, relative=False):
    """Emit the chosen row and decision. The model determines the number of active steps."""
    k,v,q = (predictive.encode(p,x) for x in (keys,values,query))
    rows = j.arange(len(q))
    def tick(carry,_):
        state, running = carry
        score, _, slot, logits = select(p,k,terminal,state,relative)
        action = j.argmax(logits,axis=1)
        alive = running & (action==FOLLOW)
        new = j.where(cut,q,v[rows,slot])
        step = j.where(running,action,-1),j.where(running,slot,-1)
        return (j.where(alive[:,None],new,state),alive),step
    _,result = jax.lax.scan(tick,(q,j.ones(len(q),bool)),None,length=6)
    return tuple(a.T for a in result)


def data(seed=972001,b=2048):
    rng=np.random.default_rng(seed)
    def vector(*shape):
        x=rng.normal(size=(*shape,32)).astype('f4')
        return x/np.linalg.norm(x,axis=-1,keepdims=True)
    rows=np.arange(b)
    key, value, query=vector(b,6),vector(b,6),vector(b)
    terminal=rng.integers(2,size=(b,6)).astype('f4')
    code=rng.integers(4,size=b)
    first,second=np.stack([rng.permutation(6)[:2] for _ in rows]).T
    present=code!=2
    key[rows[present],first[present]]=query[present]
    conflict=code==3
    key[rows[conflict],second[conflict]]=query[conflict]
    valid=code<2
    terminal[rows[valid],first[valid]]=code[valid]
    action=np.minimum(code,2).astype('i4')
    target=np.where(valid[:,None], value[rows,first],query)
    return key,value,terminal,query,action,first.astype('i4'),target


def loss(p,ema,batch,key,arm,relative=False):
    keys, values, terminal, query, action, slot, target=batch
    k,v,q=(predictive.encode(p,x) for x in (keys,values,query))
    score,a,_,logits=select(p,k,terminal,q,relative)
    ce=optax.softmax_cross_entropy_with_integer_labels
    policy=ce(logits,action).mean()
    predicted=j.einsum('bn,bnd->bd',a,v)
    predicted=j.where((action==ABSTAIN)[:,None],q,predicted)
    goal=jax.lax.stop_gradient(predictive.encode(ema,target))
    aux=j.stack([((predicted-goal)**2).mean(),(ce(score,slot)*(action!=ABSTAIN)).mean(),
                 j.array(0.),((predicted-j.roll(goal,1,axis=0))**2).mean()])
    reg=sigreg(v.reshape(-1,32),key,directions=32)
    return policy+aux[arm]+.1*reg


def fit(p,arrays,samples,arm,relative=False):
    optimizer=optax.adam(.003)
    def do(state,key):
        p,ema,opt=state
        sub,reg=jax.random.split(key)
        index=jax.random.randint(sub,(64,),0,len(arrays[0]))
        batch=tuple(x[index] for x in arrays)
        value,grad=jax.value_and_grad(loss)(p,ema,batch,reg,arm,relative)
        updates,opt=optimizer.update(grad,opt,p)
        p=optax.apply_updates(p,updates)
        ema=predictive.update_target(ema,p)
        return (p,ema,opt),value
    state=(p,predictive.initial_target(p),optimizer.init(p))
    (p,ema,_),losses=jax.lax.scan(do,state,samples)
    return p,ema,losses


def participation(x):
    z=x.astype('f8')-x.mean(axis=0,dtype='f8')
    gram=z.T@z
    return float(np.trace(gram)**2/max(1e-12,(gram**2).sum()))


if __name__=='__main__':
    from pathlib import Path
    if jax.default_backend()!='gpu' or len(jax.devices())!=1: raise RuntimeError('lease one GPU')
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--relative',action='store_true')
    args=parser.parse_args()
    out=args.root/'fits'
    out.mkdir(parents=True,exist_ok=False)
    arrays=tuple(map(j.asarray,data()))
    train=jax.jit(fit,static_argnames=('relative',))
    for seed in range(11,14):
        initial,stream=jax.random.split(jax.random.PRNGKey(seed))
        p=init(initial)
        np.savez(out/f'initial-{seed}.npz',**p)
        samples=jax.random.split(stream,1500)
        for i,name in enumerate(ARMS):
            f,e,history=train(p,arrays,samples,i,relative=args.relative)
            assert all(np.isfinite(v).all() for v in [*f.values(),*e.values(),history])
            z=np.asarray(predictive.encode(f,arrays[3]))
            ratio=participation(z)
            np.savez(out/f'{name}-{seed}.npz',**f,**{'ema_'+k:v for k,v in e.items()},
                     losses=history,participation=ratio)
            print(name,seed,sum(v.size for v in f.values()),float(history[-1]),ratio,flush=True)
