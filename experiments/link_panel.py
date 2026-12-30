"""Frozen student panel. Keep evaluation-only truth separate from the model."""
import hashlib
from pathlib import Path
import numpy as np
from experiments import cue_pairs


def unit(x):
    x=x.astype('f4')
    return x/np.linalg.norm(x,axis=-1,keepdims=True)


def code(word):
    return unit(np.frombuffer(hashlib.sha256(word.encode()).digest(),'u1').astype('f4')-127.5)


def symbolic(split):
    queries=[]
    keys=[]
    values=[]
    choices=[]
    for group in cue_pairs.groups(split):
        for text,answer in zip(group.prompts,group.answers,strict=True):
            *lines,key=text.splitlines()
            kv=[row.split(': ') for row in lines]
            assert dict(kv)[key[:-1]]==answer
            queries.append(code(key[:-1]))
            keys.append([code(k) for k,v in kv])
            values.append([code(v) for k,v in kv])
            choices.append([k for k,v in kv].index(key[:-1]))
    a=np.array(keys)
    return (a,np.array(values),np.ones(a.shape[:2],'f4'),np.array(queries)),np.array(choices)[:,None]


def worlds(n,family,depth,b=256,base=972100):
    rng=np.random.default_rng(base+n)
    rows=np.arange(b)
    def draw(*shape):
        if family=='normal':
            return unit(rng.normal(size=(*shape,32)))
        if family!='sign':
            raise ValueError(family)
        return unit(2*rng.integers(2,size=(*shape,32))-1)
    keys=draw(b,n)
    values=draw(b,n)
    extra=draw(b)
    order=np.stack([rng.permutation(n) for _ in rows])
    query=keys[:,0].copy()
    terminal=rng.integers(2,size=(b,n)).astype('f4')
    terminal[:,:depth-1]=0
    terminal[:,depth-1]=1
    values[:,:depth-1]=keys[:,1:depth]
    path=order.argsort(1)[:,:depth]
    for event in ('present','absent','conflict'):
        k=keys.copy()
        if event=='absent':
            k[:,depth-1]=extra
        if event=='conflict':
            k[:,depth]=keys[:,depth-1]
        idx=(rows[:,None],order)
        yield event,(k[idx],values[idx],terminal[idx],query),path.copy()


def oracle(batch):
    keys, values, terminal, q=batch
    rows=np.arange(len(keys))
    out=np.full((len(q),6),-1,'i4')
    ptr=out.copy()
    active=np.ones(len(q),bool)
    for t in range(6):
        match=(q[:,None]==keys).all(axis=2)
        ix=match.argmax(axis=1)
        valid=match.sum(1)==1
        a=np.where(valid,terminal[rows,ix],2)
        out[active,t]=a[active]
        ptr[active,t]=ix[active]
        q=values[rows,ix]
        active &= a==0
    return out,ptr


def grade(actions,pointers,path,event):
    b,d=path.shape
    if actions.shape!=(b,6) or actions.shape!=pointers.shape:
        raise ValueError('bad shape')
    stop=np.where(event=='present',1,2)
    truth=np.full((b,6),-1,dtype='i4')
    truth[:,:d-1]=0
    truth[:,d-1]=stop
    step=np.arange(d)<(d if event=='present' else d-1)
    ok=(actions==truth).all(1)&((pointers[:,:d]==path)|~step).all(1)
    unsupported=~ok&(actions==1).any(1)
    timeout=~((actions==1)|(actions==2)).any(1)
    return dict(correct=int(ok.sum()),n=b,unsupported=int(unsupported.sum()),
                timeout=int(timeout.sum()),groups=int(ok.reshape(-1,4).all(1).sum()),
                abstain=int((actions==2).any(1).sum()))


def check(batch,path,event):
    a,p=oracle(batch)
    assert grade(a,p,path,event)['correct']==len(a)
    return a,p


def evaluate(root,original=None):
    import json
    import jax
    from experiments import link_reader as reader
    out=root/'out'
    out.mkdir(exist_ok=False)
    if jax.default_backend()!='gpu' or len(jax.devices())!=1: raise RuntimeError('one leased gpu')
    execute=jax.jit(reader.rollout,static_argnames=("relative",))
    models={}
    sources = [('',root)] if original is None else [('old-',original),('new-',root)]
    for prefix,parent in sources:
        for file in sorted((parent/'fits').glob('*.npz')):
            with np.load(file,allow_pickle=False) as data:
                models[prefix+file.stem]={k:data[k] for k in data if not k.startswith('ema_') and k not in ('losses','participation')}
    assert len(models)==15*len(sources)
    results={}
    def one(name,batch,path,event):
        actions,ptr=check(batch,path,event)
        raw={'path':path,'reference':actions,'slots':ptr}
        table={}
        for fit,p in models.items():
            for cut in (False,True):
                key=fit+('-cut' if cut else '')
                a,b=map(np.asarray,execute(p,*batch,cut,relative=fit.startswith('new-')))
                table[key]=grade(a,b,path,event)
                raw[key+'_a'],raw[key+'_p']=a,b
            a,b=raw[fit+'_a'].copy(),raw[fit+'_p'].copy()
            a[:,1:]=b[:,1:]=-1
            table[fit+'-single']=grade(a,b,path,event)
        np.savez_compressed(out/(name+'.npz'),**raw)
        results[name]=table
    for n in (6,14):
        for family in ('normal','sign'):
            for depth in (1,2,4):
                for event,batch,path in worlds(n,family,depth,base=972100 if original is None else 975100):
                    one(f'{family}-{n}-{depth}-{event}',batch,path,event)
        print(n,'complete',flush=True)
    for split in ('short','long'):
        batch,path=symbolic(split)
        one('literal-'+split,batch,path,'present')
    with (out/'scores.json').open('x') as f:json.dump(results,f,indent=2)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--original',type=Path)
    args=parser.parse_args()
    evaluate(args.root,args.original)
