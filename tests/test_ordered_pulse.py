from experiments import ordered_pulse as perturb, cue_intervention as challenge
from experiments.qwen_forward import forward
from test_qwen_forward import _make_config, _make_weights
import numpy as np


def test_intervention_and_controls():
    rng=np.random.default_rng(971)
    cfg=_make_config(num_hidden_layers=5)
    get=_make_weights(cfg).__getitem__
    ids=np.arange(7)
    alt=ids.copy()
    alt[[0,3]]=alt[[3,0]]
    args=(forward,cfg,get)
    for t in range(2):
     for start in range(3):
      out,state,path=challenge.collect(*args,ids,start,t)
      variant,_,other=challenge.collect(*args,alt,start,t)
      pulse,zero=perturb.pulses(path,other,other)
      assert zero==0 and set(pulse)=={'ordered','reverse','other','exit','nuisance'}
      np.testing.assert_array_equal(pulse['ordered'],pulse['reverse'][::-1])
      np.testing.assert_allclose(pulse['ordered'].sum(0),pulse['exit'].sum(0),atol=1e-6)
      np.testing.assert_allclose(pulse['ordered'],pulse['nuisance'])
      repeat=challenge.intervene(*args,ids,start,t,state,np.zeros_like(pulse['ordered']))
      np.testing.assert_array_equal(out,repeat)
      moved=challenge.intervene(*args,ids,start,t,state,pulse['ordered'])
      assert not np.array_equal(out,moved)
    correct=np.zeros(256,int)
    z={k:np.tile([1.,0.],(256,1)) for k in ['base','unrelated','ordered','reverse','other','exit','nuisance']}
    for count,expected in [(51,False),(52,True)]:
     z['ordered'][:count,0]=-1
     assert perturb.grade(z,correct,0)['passed']==expected
    z['reverse'][:14,0]=-1
    assert not perturb.grade(z,correct,0)['passed']
