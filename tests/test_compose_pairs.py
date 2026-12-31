from experiments import compose_pairs as m
import numpy as np


def test_balanced_cubes_and_strict_grading():
    for split,(seed,n,size) in m.SPLITS.items():
     t=list(m.trials(split))
     assert len(set(q.prefix for q in t))==len(t)==n*8
     for i in range(0,n*8,8):
      group=t[i:i+8]
      assert len(set(x.options for x in group))==1
      assert len(set(tuple(sorted(x.prefix.splitlines()[1:-2])) for x in group))==4
      y=[]
      for q in group:
       _,*table,request,_=q.prefix.splitlines()
       pairs=dict(row.split(': ') for row in table)
       assert len(pairs)==2*size and pairs[pairs[request[-1]]]==q.answer
       y.append(q.options.index(q.answer))
      y=np.array(y).reshape(2,2,2)
      assert all((y.sum(i)==1).all() for i in range(3))
     labels=np.array([q.options.index(q.answer) for q in t])
     scores=np.eye(2)[labels]
     top=labels.copy()
     opts=np.tile([0,1],(len(labels),1))
     assert m.grade(split,scores,top,opts,labels)['passed']
     assert not m.grade(split,scores[::-1],top,opts,labels)['passed']
     scores[:]=0
     assert m.grade(split,scores,top,opts,labels)['ties']==len(labels)
