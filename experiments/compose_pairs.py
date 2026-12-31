"""A balanced counterfactual panel for two consecutive lookups."""
from itertools import product
import string
from typing import NamedTuple
import numpy as np


class Trial(NamedTuple):
    prefix: str
    options: tuple[str,str]
    answer: str


SPLITS={'dev': (978001,16,3),'short':(978002,32,3),'long':(978003,32,6)}
HEADER='Follow exactly two links. Give only the final word.\n'


def trials(split):
    seed,count,n=SPLITS[split]
    rng=np.random.default_rng(seed)
    upper=list(string.ascii_uppercase)
    lower=list(string.ascii_lowercase)
    left,right=(upper,lower) if split=='dev' else (lower,upper)
    vocab=('red blue green black brown orange purple white yellow pink gray silver gold'
           if split=='dev' else 'apple bear tree horse moon bird road sun cat lake car box glass stone leaf')
    for _ in range(count):
        source=rng.choice(left,n,replace=False)
        middle=rng.choice(right,n,replace=False)
        words=rng.choice(vocab.split(),n,replace=False)
        first,second=rng.permutation(n),rng.permutation(n)
        options=tuple(sorted(words[:2]))
        for side,flip,swap in product(range(2),repeat=3):
            a=middle.copy()
            b=words.copy()
            if flip:a[[0,1]]=a[[1,0]]
            if swap:b[[0,1]]=b[[1,0]]
            text=HEADER+''.join(f'{source[i]}: {a[i]}\n' for i in first)
            text+=''.join(f'{middle[i]}: {b[i]}\n' for i in second)
            text+=f'Start: {source[side]}\nAnswer:'
            yield Trial(text,options,words[side^flip^swap])


def tokenize(split,tokenizer):
    def encode(text):
        ids=tokenizer.encode(text,add_special_tokens=False).ids
        if tokenizer.decode(ids,skip_special_tokens=False)!=text:
            raise ValueError('round trip')
        return ids
    ids,options,labels=[],[],[]
    seen=set()
    for trial in trials(split):
        row=encode(trial.prefix)
        if tuple(row) in seen:
            raise ValueError('duplicate')
        seen.add(tuple(row))
        opt=[]
        for word in trial.options:
            token=encode(' '+word)
            if len(token)!=1 or encode(trial.prefix+' '+word)!=row+token:
                raise ValueError('candidate boundary')
            opt.append(token[0])
        if opt[0]==opt[1]:raise ValueError('ambiguous')
        ids.append(row)
        labels.append(trial.options.index(trial.answer))
        options.append(opt)
    if len(set(map(len,ids)))!=1:raise ValueError('variable tokenization')
    return tuple(np.asarray(x,dtype=np.int32) for x in (ids,options,labels))


def grade(split,scores,top,choices,labels):
    n=SPLITS[split][1]
    if scores.shape!=(n*8,2) or not np.isfinite(scores).all():
        raise ValueError('scores')
    if choices.shape!=scores.shape or top.shape!=labels.shape or labels.shape!=(8*n,):
        raise ValueError('shapes')
    if not np.isin(labels,(0,1)).all():raise ValueError('labels')
    row=np.arange(len(labels))
    margins=scores[row,labels]-scores[row,1-labels]
    good=margins>0
    complete=int(good.reshape(n,8).all(1).sum())
    return dict(groups=n,complete=complete,correct=int(good.sum()),total=len(labels),
                ties=int((margins==0).sum()),top1=int((top==choices[row,labels]).sum()),
                mean_margin=float(margins.mean()),
                passed=bool(complete*4>=3*n and 10*good.sum()>=9*len(labels)))
