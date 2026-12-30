"""Learn an interface to a second record representation using single-step predictions."""
from pathlib import Path
import json
import argparse

import numpy as np
import jax
import jax.numpy as j
import optax

from experiments import link_panel as panel, link_reader as reader
from jepa_play.predictive import encode

ARMS = ('latent','raw','shuffled')
SEEDS = (11,12,13)



def basis():
    return np.linalg.qr(np.random.default_rng(976000).normal(size=(32,32)))[0].astype('f4')


def load(file):
    with np.load(file,allow_pickle=False) as z:
        return dict(z)


def attention(p,keys,query,terminal):
    return reader.select(p,encode(p,keys),terminal,encode(p,query),relative=True)[1]


def reader_fit(readers,seed):
    data=load(readers/'fits'/f'predictive-{seed}.npz')
    return {k:x for k,x in data.items() if not k.startswith('ema_') and k not in ('participation','losses')}


def examples(p):
    k,v,t,q,act,_,y = reader.data(976001)
    use = act==reader.FOLLOW
    weights = attention(p,k[use],q[use],t[use])
    mix = j.einsum('bn,bnd->bd',weights,(v[use]@basis()))
    return mix,j.asarray(y[use])


def loss(w,p,x,y,arm):
    truth = jax.lax.stop_gradient(encode(p,y))
    pred = x@w
    actual = encode(p,pred)
    return j.stack([j.mean((actual-truth)**2),j.mean((pred-y)**2),
                    j.mean((actual-j.roll(truth,1,axis=0))**2)])[arm]


def fit(p,x,y,idx,arm):
    opt = optax.adam(.003)
    w = j.eye(32)
    def step(state,i):
        w,o = state
        val,g = jax.value_and_grad(loss)(w,p,x[i],y[i],arm)
        update,o = opt.update(g,o,w)
        return (optax.apply_updates(w,update),o),val
    (w,_),values = jax.lax.scan(step,(w,opt.init(w)),idx)
    return w,values


def rollout(p,w,keys,foreign,terminal,query,cut):
    k,q = encode(p,keys),encode(p,query)
    def step(carry,_):
        state,running = carry
        _,weights,slot,logits = reader.select(p,k,terminal,state,relative=True)
        action = j.argmax(logits,axis=1)
        alive = running & (action==reader.FOLLOW)
        x = j.einsum('bn,bnd->bd',weights,foreign)
        predicted = encode(p,x@w)
        nxt = j.where(cut,q,predicted)
        return (j.where(alive[:,None],nxt,state),alive),(
            j.where(running,action,-1),j.where(running,slot,-1))
    _,res = jax.lax.scan(step,(q,j.ones(len(q),bool)),None,length=6)
    return tuple(a.T for a in res)


def preflight(readers):
    r=basis()
    np.testing.assert_allclose(r@r.T,np.eye(32),rtol=0,atol=5e-7)
    for seed in SEEDS:
        p=reader_fit(readers,seed)
        assert sum(v.size for v in p.values())==4403
        assert all(np.isfinite(v).all() and v.dtype==np.float32 for v in p.values())
    x,y=examples(p)
    assert len(y)>400 and x.shape==y.shape
    for i in range(3):
        value,grad=jax.value_and_grad(loss)(j.eye(32),p,x[:64],y[:64],i)
        assert np.isfinite(value) and np.isfinite(grad).all() and np.linalg.norm(grad)>0
        w,log=fit(p,x,y,j.arange(128).reshape(2,64),i)
        assert np.isfinite(w).all() and log.shape==(2,)
    for event,batch,path in panel.worlds(6,'normal',4,b=16,base=35):
        panel.check(batch,path,event)
        keys,v,t,q=batch
        ref=reader.rollout(p,*batch,relative=True)
        out=rollout(p,r.T,keys,v@r,t,q,False)
        cut=rollout(p,r.T,keys,v@r,t,q,True)
        for a,b,c in zip(ref,out,cut,strict=True):
            np.testing.assert_array_equal(a[:,0],b[:,0])
            np.testing.assert_array_equal(a[:,0],c[:,0])
    print('preflight passed',len(x),flush=True)


def train(readers,root):
    folder=root/'fit'
    folder.mkdir()
    run=jax.jit(fit)
    for seed in SEEDS:
        p=reader_fit(readers,seed)
        x,y=examples(p)
        idx=jax.random.randint(jax.random.PRNGKey(seed),(1500,64),0,len(y))
        for i,name in enumerate(ARMS):
            w,log=map(np.asarray,run(p,x,y,idx,i))
            assert log.shape==(1500,) and np.isfinite(log).all()
            assert w.shape==(32,32) and np.isfinite(w).all()
            np.savez(folder/f'{seed}-{name}.npz',w=w,losses=log)
            print(seed,name,float(log[-1]),flush=True)


def evaluate(readers,root):
    folder=root/'panels'
    folder.mkdir()
    models={}
    r=basis()
    run=jax.jit(rollout)
    hard=jax.jit(lambda p,*batch: reader.rollout(p,*batch,relative=True))
    for seed in SEEDS:
        p=reader_fit(readers,seed)
        weights={name:load(root/f'fit/{seed}-{name}.npz')['w'] for name in ARMS}
        models[seed]=p,dict(weights,inverse=r.T,initial=np.eye(32,dtype='f4'),cut=weights['latent'])
    scores={}
    def one(name,event,batch,path):
        panel.check(batch,path,event)
        table={}
        tape={'path':path}
        k,v,t,q=batch
        external=v@r
        for seed,(p,weights) in models.items():
            ref=tuple(map(np.asarray,hard(p,*batch)))
            for arm in ['hard',*weights]:
                key=f'{arm}-{seed}'
                a,b=ref if arm=='hard' else tuple(map(np.asarray,run(p,weights[arm],k,external,t,q,arm=='cut')))
                for u,z in zip((a,b),ref,strict=True):
                    np.testing.assert_array_equal(u[:,0],z[:,0])
                table[key]=panel.grade(a,b,path,event)
                tape[key+'_a'],tape[key+'_p']=a,b
        np.savez_compressed(folder/f'{name}.npz',**tape)
        scores[name]=table
    for n in (6,14):
        for family in ('normal','sign'):
            for depth in (1,2,4):
                for event,batch,path in panel.worlds(n,family,depth,base=976100):
                    one(f'{family}-{n}-{depth}-{event}',event,batch,path)
    for split in ('short','long'):
        one('literal-'+split,'present',*panel.symbolic(split))
    with (folder/'scores.json').open('x') as f:
        json.dump(scores,f,indent=2)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('check','fit','test'))
    parser.add_argument('readers',type=Path)
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    if args.mode!='check' and (jax.default_backend()!='gpu' or len(jax.devices())!=1):
        raise RuntimeError('one leased gpu')
    if args.mode=='check':
        preflight(args.readers)
    elif args.mode=='fit':
        args.root.mkdir(parents=True,exist_ok=True)
        train(args.readers,args.root)
    else:
        evaluate(args.readers,args.root)
