import jax
import jax.numpy as jnp
import numpy as np
from experiments import link_reader as reader, link_panel as panel


def test_separated_outcomes_and_target():
    table=reader.data(seed=26,b=64)
    keys,_,_,cue,action,_,_=table
    count=(keys==cue[:,None,:]).all(2).sum(1)
    np.testing.assert_array_equal(count==1,action!=reader.ABSTAIN)
    p=reader.init(jax.random.PRNGKey(11))
    assert sum(v.size for v in p.values())==4403
    target=reader.predictive.initial_target(p)
    g=jax.grad(reader.loss,1)(p,target,tuple(map(jnp.asarray,table)),jax.random.PRNGKey(7),0)
    assert not any(np.count_nonzero(v) for v in g.values())


def test_stop_and_feedback_cut():
    p=reader.init(jax.random.PRNGKey(11))
    x=reader.data(seed=26,b=16)[:4]
    a,b=reader.rollout(p,*x,True)
    np.testing.assert_array_equal(a[:,1:]==-1,a[:,:-1]!=0)
    follows=np.asarray(a[:,0]==0)
    assert np.all(np.asarray(a)[follows]==0)
    assert np.all(np.asarray(b)[follows]==np.asarray(b)[follows,:1])


def test_rollout_grade_includes_route_and_refusal():
    for event,x,path in panel.worlds(6,'sign',4,b=16,base=35):
        action,ptr=panel.check(x,path,event)
        ptr[0,0]=(ptr[0,0]+1)%6
        counts=panel.grade(action,ptr,path,event)
        assert counts['correct']==15
        assert counts['unsupported']==int(event=='present')
        action[1]=0
        assert panel.grade(action,ptr,path,event)['timeout']==1
