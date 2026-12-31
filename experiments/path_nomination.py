"""One geometry nomination per eligible model. No labels or scores."""
from pathlib import Path
from itertools import permutations
import sys, json
import numpy as np
orders=list(permutations(range(3)))
def describe(delta):
    d=np.linalg.norm(delta,axis=-1,keepdims=True)
    if not np.isfinite(d).all() or (d<1e-8).any():
        return None
    u=delta/d
    tri=(u @ u.swapaxes(-1,-2))[:,[0,0,1],[1,2,2]]
    return np.concatenate([d[...,0]/np.linalg.norm(d[...,0],axis=1,keepdims=True),tri],axis=1)
def signatures(delta):
    if describe(delta) is None:return None
    return np.stack([describe(delta[:,p,:]) for p in orders],axis=1)
def measure(s,ref):
    if s is None:return None
    dist=np.linalg.norm(s-ref,axis=2)
    gap=(dist[:,1:].min(1)-dist[:,0]).reshape(-1,4).mean(1)
    return dict(median=float(np.median(gap)),wins=int(np.sum(gap>1e-10)),groups=len(gap),
                ties=int(np.sum(abs(gap)<=1e-10)),gaps=gap.tolist())
def steps(x,l,t,center=True):
    part=np.asarray(x[:,l:l+4,t,:],dtype='f8')
    if center:part=part-part[:64].mean(0)
    return np.diff(part,axis=1)
def nominate(x):
    assert x.ndim==4 and x.shape[0]==128 and x.shape[2]==2 and x.shape[1]>=7
    train=[]
    for l in range(x.shape[1]-3):
        for t in (0,1):
            s=signatures(steps(x[:64],l,t))
            if s is None:continue
            ref=np.median(s[:,0],axis=0)
            a=measure(s,ref)
            train.append(dict(start=l,position=t,ref=ref.tolist(),**a))
    if not train:return dict(passed=False,train=[])
    pick=max(train,key=lambda a:a['median'])
    l,t,ref=pick['start'],pick['position'],np.array(pick['ref'])
    adj=l+4 if l+7<x.shape[1] else l-4
    other=measure(signatures(steps(x,adj,t)[64:]),ref) if adj>=0 else None
    check=measure(signatures(steps(x,l,t)[64:]),ref)
    raw=signatures(steps(x,l,t,False))
    rawcheck=measure(raw[64:],np.median(raw[:64,0],axis=0)) if raw is not None else None
    ok=check is not None and check['median']>0 and check['wins']>=12
    return dict(passed=ok,train=train,chosen=pick,validation=check,raw=rawcheck,adjacent=other)
if __name__=='__main__':
    data=np.load(sys.argv[1],allow_pickle=False,mmap_mode='r')
    result=nominate(data)
    with Path(sys.argv[2]).open('x') as out:json.dump(result,out,indent=2,allow_nan=False)
    print(result['passed'],result.get('chosen',{}).get('start'),result.get('chosen',{}).get('position'))
    for k in ['validation','raw','adjacent']:
        print(k,{a:b for a,b in (result.get(k) or {}).items() if a!='gaps'})
