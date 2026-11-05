import numpy as np
import pytest
from soku_rl.rl.decision_retrieval import causal_keys,DecisionIndex,neighbor_distribution


def obs(n):
    x=np.zeros((n,1481),np.float32);x[:,0]=1
    return x


def test_keys_causal_and_missing_prefix_explicit():
    x=obs(20);z=np.random.default_rng(4).normal(size=(20,128)).astype(np.float32)
    keys,g=causal_keys(z,x,[0,9])
    assert keys.shape==(2,532)
    assert np.allclose(keys[0,-4:],[0,0,0,.15])
    z[10:]=1000;x[10:]=99
    after,_=causal_keys(z,x,[0,9])
    assert np.array_equal(keys,after)


def test_compatibility_exclusion_and_no_invented_neighbor():
    b=dict(keys=np.array([[0.,0.],[1,0],[2,0]],np.float32),gates=np.array([[0],[0],[1]]),
        targets=np.eye(63,dtype=bool)[:3],game=np.array([0,1,2]),seat=np.zeros(3,int),chain=np.array(['a','b','c']))
    index=DecisionIndex(b,'cpu')
    ids,d=index.query([[0.,0.]],[[0]],excluded_games=[0],k=2)
    assert ids.tolist()==[[1,-1]]
    q,valid=neighbor_distribution(b,ids,d)
    assert valid.tolist()==[True] and q[0,1]==1
    ids,d=index.query([[0.,0.]],[[3]],k=2)
    q,valid=neighbor_distribution(b,ids,d)
    assert not valid.any() and not q.any()


def test_repeated_chain_and_game_capped():
    b=dict(keys=np.arange(10,dtype=np.float32)[:,None],gates=np.zeros((10,1),int),
        targets=np.eye(63,dtype=bool)[:10],game=np.array([0]*5+[1]*5),seat=np.zeros(10,int),
        chain=np.array(['a','a','b','c','d','e','e','f','g','h']))
    ids,d=DecisionIndex(b,'cpu').query([[0.]],[[0]],k=8)
    assert ids[0,:4].tolist()==[0,2,5,7] and (ids[0,4:]==-1).all()


def test_bad_feature_rejected():
    x=obs(3);x[0,0]=np.nan
    with pytest.raises(ValueError):causal_keys(np.ones((3,128),np.float32),x,[0])
