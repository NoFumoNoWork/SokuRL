import numpy as np
import pytest
from audit_reference_validation import compare,rows_metric
from audit_reference_validation import score_episodes
from compare_reference_experiment import clustered_delta
import torch
from sb3_contrib.common.recurrent.type_aliases import RNNStates


def test_node_degradation_and_top1_changes_are_not_hidden_by_average():
    a=dict(nll=np.array([.1,.2,.3]),correct=np.array([True,False,True]),mode=np.array([0,1,2]),value=np.zeros(3))
    b=dict(nll=np.array([.4,.1,.3]),correct=np.array([False,True,True]),mode=np.array([1,0,2]),value=np.array([.2,-.1,0]))
    result=compare(a,b,np.arange(3))
    assert result['decision']['correct_lost']==1 and result['decision']['top1_changed']==1
    assert result['decision']['nll_worse_over_01']==1
    assert result['hit_combo']['correct_gained']==1
    assert result['guard_anchor']['top1_changed']==0
    assert result['decision']['value_delta_rms']==pytest.approx(.2)


def test_group_metrics_use_exact_membership_labels():
    m=rows_metric(np.array([1.,2.,3.]),np.array([True,False,True]),np.array([0,1,2]),np.zeros(3),np.arange(3))
    assert m['hit_combo']['nll']==2 and m['hit_combo']['accuracy']==0
    assert sum(v['labels'] for v in m.values())==3


def test_game_cluster_interval_does_not_treat_nodes_as_independent_games():
    result=clustered_delta(np.array([1.,1.,-1.]),np.array([0,0,1]),2)
    assert result['mean']==pytest.approx(1/3)
    assert result['cluster_bootstrap95']==[-1.,1.]


def test_independent_sequence_packing_preserves_order_and_causality():
    class Policy:
        def _latents(self,x,states,starts):
            b=states.pi[0].shape[1];v=x.reshape(b,-1,1).cumsum(1)+states.pi[0][0,:,0,None,None]
            hidden=torch.zeros(1,b,256);hidden[0,:,0]=v[:,-1,0]
            pair=(hidden,torch.zeros_like(hidden))
            return v.reshape(-1,1),v.reshape(-1,1),RNNStates(pair,pair)
        def _distribution(self,x,pi):
            class Result:pass
            result=Result();result.distribution=torch.distributions.Categorical(logits=torch.cat((pi,-pi),1));return result
        def value_net(self,v):return v
    def episode(values):
        n=len(values);return dict(obs=np.array(values,np.float32)[:,None],valid=np.ones(n,bool),acceptable_actions=np.tile([True,False],(n,1)))
    episodes=[episode([1,2,3]),episode([-1,-2,-3]),episode([4,5])]
    with torch.inference_mode():
        serial=score_episodes(Policy(),episodes,'cpu',2,1);packed=score_episodes(Policy(),episodes,'cpu',2,8)
        for a,b in zip(serial,packed):
            for key in a:np.testing.assert_array_equal(a[key],b[key])
        changed=[episode([1,2,999]),episodes[1],episodes[2]]
        altered=score_episodes(Policy(),changed,'cpu',2,8)
    np.testing.assert_array_equal(packed[0]['nll'][:2],altered[0]['nll'][:2])
    np.testing.assert_array_equal(packed[1]['value'],altered[1]['value'])
