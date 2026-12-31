import numpy as np
from experiments.path_nomination import signatures, nominate

def plant(seed, width, scale, pulse):
    rng=np.random.default_rng(seed)
    q=np.linalg.qr(rng.normal(size=(width,3)))[0]
    offset=rng.normal(size=width)
    init=np.array([.5,-1.,2.])
    op=np.array([[.7,-.6,.2],[.4,.1,.5],[-.3,.2,.3]])
    base=[init]
    for _ in range(3): base.append(op@base[-1])
    live=np.stack(base)
    play=np.stack(base)
    play[1:,0]+=pulse
    live[1,0]+=pulse
    for i in [2,3]: live[i]=op@live[i-1]
    return np.array([scale*(v@q.T)+offset for v in [live,play]])

def test_boundary():
    for seed in [0,1]:
        for width in [5,17]:
            for scale in [.5,2.]:
                same=plant(seed,width,scale,0)
                pulse=plant(seed,width,scale,1)
                np.testing.assert_allclose(same[0],same[1],atol=1e-10)
                np.testing.assert_allclose(pulse[0,1],pulse[1,1],atol=1e-10)
                assert np.linalg.norm(pulse[0,-1]-pulse[1,-1])>=.25*scale
                shape=signatures(np.diff(same,axis=1))
                np.testing.assert_allclose(shape,signatures(np.diff(plant(9,8,1.,0),axis=1)),atol=1e-10)
                assert np.linalg.norm(shape[0,0]-shape[0,-1])>.1

def test_selection():
    rng=np.random.default_rng(970)
    z=np.zeros((128,10,2,9))
    assert not nominate(z)['passed']
    step=rng.normal(size=(128,1,2,9))
    rev=step*np.arange(10)[None,:,None,None]
    assert not nominate(rev)['passed']
    z[:,2:6,1,:]=np.stack([plant(i,9,1,0)[0] for i in range(128)])
    z[:,:2,1,:]=z[:,2:3,1,:]
    z[:,6:,1,:]=z[:,5:6,1,:]
    result=nominate(z)
    assert result['passed'] and result['chosen']['start']==2 and result['chosen']['position']==1
    z[64:]=0
    assert nominate(z)['chosen']==result['chosen']

if __name__=='__main__':
    test_boundary()
    test_selection()
    print('Synthetic depth selection, symmetry, stationary, and pulse checks passed')
