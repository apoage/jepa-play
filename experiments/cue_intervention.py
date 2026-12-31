"""Fresh intervention. Outputs are full controlled comparisons, no donor parameters."""
import argparse
import functools
from pathlib import Path
import numpy as np
from experiments import qwen_decide as base, cue_pairs, ordered_pulse as perturb


def intervene(forward, config, get, seq, start, pos, state, pattern):
    def patch(index, x):
        i = index - start - 1
        if not 0 <= i < 3:
            return x
        return x.at[pos-2].add(pattern[i])
    return np.asarray(forward(config, get, seq, start=start,
                              state=state if start else None, pulse=patch))


def collect(forward, config, get, seq, start, pos):
    hist = []
    def record(index, x):
        if start <= index <= start+3:
            hist.append(x)
    logits = np.asarray(forward(config, get, seq, tap=record))
    if len(hist) != 4 or not np.isfinite(logits).all():
        raise ValueError('baseline')
    return logits, hist[0], np.stack([np.asarray(x[pos-2]) for x in hist])


def run(root, model, manifest, start, pos, output):
    import jax
    from experiments.qwen_forward import forward
    source = root/model
    base.verify_model_root(model,source,manifest)
    tok = base.load_tokenizer(source)
    seq, opts, _ = cue_pairs.tokenize('pulse',tok)
    assert seq.shape == (256,26) and pos in (0,1)
    if jax.default_backend()!='gpu' or len(jax.devices())!=1:
        raise RuntimeError('one leased device required')
    _,plain,reader,reference = base.load_runtime()
    w = reader(source)
    get = functools.lru_cache(None)(w)
    if not 0 <= start <= w.config['num_hidden_layers']-3:
        raise ValueError('window')
    output.mkdir(parents=True,exist_ok=False)
    args = forward,w.config,get
    records = {arm:[] for arm in ('base','unrelated','ordered','reverse','exit','other','nuisance')}
    zero, energy = [], []
    with jax.default_matmul_precision('highest'):
        for i in range(0,len(seq),4):
            group=seq[i:i+4]
            alt=group.copy()
            alt[:,[18,22]]=group[:,[22,18]]
            main=[collect(*args,row,start,pos) for row in group]
            for j,row in enumerate(group):
                logits,state,curve=main[j]
                if not i and not j:
                    second=np.asarray(plain(w.config,get,row))
                    np.testing.assert_array_equal(second,logits)
                    diff=float(np.abs(logits-np.asarray(reference(w.config,get,row))).max())
                    if not diff<=1e-5:raise ValueError('reference mismatch')
                    print(model,'numerical error',diff,flush=True)
                ctrl,_,nuisance=collect(*args,alt[j],start,pos)
                changes,missing=perturb.pulses(curve,main[j^2][2],nuisance)
                zero.append(missing)
                energy.append(np.linalg.norm(changes['ordered'],axis=1))
                repeat=intervene(*args,row,start,pos,state,np.zeros_like(changes['ordered']))
                np.testing.assert_array_equal(logits,repeat)
                option=opts[i+j]
                records['base'].append(logits[option])
                records['unrelated'].append(ctrl[option])
                for name,p in changes.items():
                    a=intervene(*args,row,start,1-pos if name=='other' else pos,state,p)
                    if not np.isfinite(a).all():raise ValueError('nonfinite intervention')
                    records[name].append(a[option])
            if i%16==12:print(model,i+4,flush=True)
    np.savez(output/'panel.npz',seq=seq,options=opts,start=start,pos=pos,zero=zero,energy=energy,**records)


def score(path):
    """Derive the correct choice independently from the unique key in the token table."""
    with np.load(path,allow_pickle=False) as data:
        seq,opts=data['seq'],data['options']
        if seq.shape!=(256,26) or opts.shape!=(256,2):
            raise ValueError('bad panel dimensions')
        mask=seq[:,:24:4]==seq[:,[-2]]
        if not (mask.sum(1)==1).all():
            raise ValueError('ambiguous key')
        truth=seq[:,2:24:4][mask]
        idx=opts==truth[:,None]
        if not (idx.sum(1)==1).all():
            raise ValueError('ambiguous choice')
        if data['zero'].shape!=(256,) or not np.isin(data['zero'],[0,1,2,3]).all():
            raise ValueError('invalid zero counts')
        return perturb.grade({k:data[k] for k in ('base','unrelated','ordered','reverse','exit','other','nuisance')},
                             idx.argmax(1),int(data['zero'].sum()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=base.ALLOWED_MODELS,required=True)
    for k in ('root','manifest','output'):p.add_argument('--'+k,type=Path,required=True)
    for k in ('start','pos'):p.add_argument('--'+k,type=int,required=True)
    run(**vars(p.parse_args()))
    print(score(p.parse_args().output/"panel.npz"))
