import jax
import jax.numpy as jnp
import numpy as np
from experiments import link_reader as reader


def test_relative_self_score_is_constant_and_ties_are_visible():
    p=reader.init(jax.random.PRNGKey(12))
    x=jax.random.normal(jax.random.PRNGKey(10),(16,5,32))
    keys=x.at[:,2].set(x[:,0])
    score,_,_,_=reader.select(p,keys,jnp.zeros((16,5)),x[:,0],relative=True)
    np.testing.assert_allclose(score[:,[0,2]],np.sqrt(32),rtol=2e-6)
    assert np.all(np.asarray(score[:,1])<np.asarray(score[:,0]))


def test_relative_follow_is_local_and_target_gradients_stop():
    p=reader.init(jax.random.PRNGKey(12))
    x=tuple(map(jnp.asarray,reader.data(seed=17,b=16)))
    grad=jax.grad(reader.loss,argnums=1)(p,reader.predictive.initial_target(p),x,
                                          jax.random.PRNGKey(11),0,True)
    assert not any(np.count_nonzero(v) for v in grad.values())
    for a,b in zip(reader.rollout(p,*x[:4],relative=True),
                   reader.rollout(p,*x[:4],True,True),strict=True):
        np.testing.assert_array_equal(a[:,0],b[:,0])
