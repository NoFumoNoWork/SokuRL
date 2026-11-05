"""Loss-strength changes must not change PPO ownership or target semantics."""
import copy
import pytest
import torch
from stable_baselines3 import PPO
import gymnasium as gym
from soku_rl.rl.takeover_training import ActorBC
from soku_rl.rl.action63_teacher import Action63DAgger


def model():
    return PPO('MlpPolicy',gym.make('CartPole-v1'),n_steps=8,batch_size=4,
        policy_kwargs=dict(net_arch=dict(pi=[8],vf=[8])),seed=7,device='cpu',max_grad_norm=100.)


def guide(attack=10.,reaction=10.):
    g=object.__new__(Action63DAgger)
    g.bc_weighting=dict(attack=attack,reaction=reaction)
    return g


def row(action,native):
    return dict(action=action,context=dict(valid=True,teacher_action=action,own_action=native))


def test_priority_scope_and_no_double_boost():
    rows=[row(0,0),row(44,0),row(44,97),row(0,97),row(44,300)]
    assert guide().bc_sample_weights(rows)==[10.,1.,10.,10.,1.]
    assert guide(1.,1.).bc_sample_weights(rows) is None
    rows[0]['context']['valid']=False
    with pytest.raises(ValueError):guide().bc_sample_weights(rows)


def test_ones_preserve_default_and_ten_scales_loss_and_gradient():
    torch.set_num_threads(2)
    base=model();ones=model();strong=model()
    observations=torch.tensor([[.1,.2,.3,.4]]*8)
    actions=torch.ones(8,dtype=torch.long)
    before=copy.deepcopy(base.policy.state_dict())
    adam=copy.deepcopy(strong.policy.optimizer.state_dict())
    a=ActorBC(base,.1,.001).step(observations,actions)
    b=ActorBC(ones,.1,.001).step(observations,actions,sample_weights=torch.ones(8))
    c=ActorBC(strong,.1,.001).step(observations,actions,sample_weights=torch.full((8,),10.))
    assert all(torch.equal(v,ones.policy.state_dict()[k]) for k,v in base.policy.state_dict().items())
    assert b['weighted_nll']==a['nll']
    assert c['nll']==pytest.approx(a['nll'])
    assert c['weighted_nll']==pytest.approx(10*a['nll'])
    assert c['gradient_norm']==pytest.approx(10*a['gradient_norm'],rel=1e-5)
    assert not c['gradient_clipped']
    for k,v in before.items():
        if 'value_net' in k:
            assert torch.equal(v,strong.policy.state_dict()[k])
    assert strong.policy.optimizer.state_dict()==adam
    normal=base.policy.action_net.weight.detach()-before['action_net.weight']
    boosted=strong.policy.action_net.weight.detach()-before['action_net.weight']
    assert torch.allclose(boosted,normal*10,atol=3e-9)


@pytest.mark.parametrize('weights',[[0.]*8,[-1.]*8,[float('nan')]*8,[float('inf')]*8,[101.]*8,[1.]*7])
def test_bad_weights_rejected(weights):
    m=model();before=copy.deepcopy(m.policy.state_dict())
    with pytest.raises(ValueError):
        ActorBC(m,.1,.001).step(torch.zeros(8,4),torch.ones(8,dtype=torch.long),sample_weights=weights)
    assert all(torch.equal(v,m.policy.state_dict()[k]) for k,v in before.items())


def test_weighting_restore_mismatch_stops_before_loading_state():
    from soku_rl.policy.action63 import contract
    g=guide()
    with pytest.raises(ValueError,match='weighting contract mismatch'):
        g.restore_state(dict(action63_contract=contract(),bc_weighting=dict(attack=1.,reaction=1.)))


def test_weighted_checkpoint_restores_same_next_update(tmp_path):
    from soku_rl.rl.takeover_training import save_bundle,restore_bundle
    m=model();bc=ActorBC(m,.1,.001)
    x=torch.zeros(8,4);y=torch.ones(8,dtype=torch.long);weights=torch.full((8,),10.)
    bc.step(x,y,sample_weights=weights)
    identity=dict(bc_weighting=dict(attack=10.,reaction=10.))
    path=save_bundle(tmp_path/'weighted',m,bc,dict(contract=identity),identity)
    bc.step(x,y,sample_weights=weights)
    restored,other,state=restore_bundle(path,gym.make('CartPole-v1'),'cpu',identity,.1,.001,
        model_loader=lambda path,env,device:PPO.load(path,env=env,device=device))
    other.step(x,y,sample_weights=weights)
    assert state['contract']==identity
    assert all(torch.equal(v,restored.policy.state_dict()[k]) for k,v in m.policy.state_dict().items())


def test_clipping_does_not_cancel_uniform_boost_or_change_ppo_limit():
    a=model();b=model();a.max_grad_norm=b.max_grad_norm=.05
    before=a.policy.action_net.bias.detach().clone()
    x=torch.zeros(8,4);y=torch.ones(8,dtype=torch.long)
    normal=ActorBC(a,.1,.001).step(x,y)
    boosted=ActorBC(b,.1,.001).step(x,y,sample_weights=[10.]*8)
    assert normal['gradient_clipped'] and boosted['gradient_clipped']
    assert boosted['gradient_clip_limit']==pytest.approx(.5)
    assert a.max_grad_norm==b.max_grad_norm==.05
    assert torch.allclose(b.policy.action_net.bias-before,10*(a.policy.action_net.bias-before),atol=1e-9)
