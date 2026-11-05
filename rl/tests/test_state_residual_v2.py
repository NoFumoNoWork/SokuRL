import copy

import numpy as np
import pytest
import torch
from gymnasium import spaces

from soku_rl.policy.action63 import INDEX
from soku_rl.rl.action63 import Action63Policy
from soku_rl.rl.danger_tokens import DangerTokenFeatures
from soku_rl.rl.source_training import critic_state,tree_equal
from soku_rl.rl.state_residual import (
    StateResidualAction63Policy,NormalizedStateResidualAction63Policy,
    CONTRACT,NORMALIZED_CONTRACT,
)
from soku_rl.rl.takeover_training import ActorBC
from test_state_residual import policy,observations


def test_v2_initial_distribution_and_critic_remain_bit_identical():
    base=policy(Action63Policy);old=policy(StateResidualAction63Policy)
    new=policy(NormalizedStateResidualAction63Policy);x=observations()
    assert CONTRACT['schema']!=NORMALIZED_CONTRACT['schema']
    for key,value in old.state_dict().items():
        assert torch.equal(value,new.state_dict()[key])
    torch.testing.assert_close(base.get_distribution(x).distribution.probs,
        new.get_distribution(x).distribution.probs,rtol=0,atol=0)
    torch.testing.assert_close(base.predict_values(x),new.predict_values(x),rtol=0,atol=0)
    hidden=new.state_branch.network[:-1](new.state_branch.inputs(x))
    normalized=new.state_branch.hidden_norm(hidden)
    assert normalized.square().mean().sqrt()>.9
    assert normalized.square().mean().sqrt()>5*hidden.square().mean().sqrt()


def test_v2_optimizer_groups_are_disjoint_complete_and_keep_main_defaults():
    p=policy(NormalizedStateResidualAction63Policy)
    groups={g['group_name']:g for g in p.optimizer.param_groups}
    assert groups['main']['eps']==1e-5
    assert groups['state_residual_v2']['eps']==1e-8
    assert all(g['lr']==3e-5 for g in groups.values())
    main={id(v) for v in groups['main']['params']}
    branch={id(v) for v in groups['state_residual_v2']['params']}
    assert not main&branch
    assert branch=={id(v) for v in p.state_branch.parameters()}
    assert main|branch=={id(v) for v in p.parameters()}


def test_v2_keeps_zero_start_then_upstream_gradient_and_actor_only_bc():
    from types import SimpleNamespace
    p=policy(NormalizedStateResidualAction63Policy);x=observations()
    y=torch.tensor([INDEX['5A'],INDEX['5B'],INDEX['5move'],INDEX['6D']])
    p.optimizer.zero_grad(set_to_none=True)
    (-p.get_distribution(x).log_prob(y).mean()).backward()
    assert torch.count_nonzero(p.state_branch.network[0].weight.grad)==0
    assert torch.count_nonzero(p.state_branch.network[-1].weight.grad)>0
    p.optimizer.zero_grad(set_to_none=True)
    critic=critic_state(p);adam=copy.deepcopy(p.optimizer.state_dict())
    before=copy.deepcopy(p.state_branch.state_dict())
    bc=ActorBC(SimpleNamespace(policy=p,max_grad_norm=.5,action_space=p.action_space),.1,.001)
    for _ in range(3):bc.step(x,y,sample_weights=[10.]*4)
    assert not tree_equal(before,p.state_branch.state_dict())
    assert not torch.equal(before['network.0.weight'],p.state_branch.network[0].weight)
    assert tree_equal(critic,critic_state(p)) and tree_equal(adam,p.optimizer.state_dict())


def test_v2_forced_continuation_has_no_actor_gradient_and_mask_is_last():
    p=policy(NormalizedStateResidualAction63Policy);x=observations()
    with torch.no_grad():p.state_branch.network[-1].bias[INDEX['6C']]=100
    probabilities=p.get_distribution(x).distribution.probs
    assert probabilities[0,INDEX['6C']]==0
    assert probabilities[1,INDEX['6C']]>.99
    assert probabilities[2,INDEX['5move']]==1
    p.optimizer.zero_grad(set_to_none=True)
    (-p.get_distribution(x[2:3]).log_prob(torch.tensor([INDEX['5move']])).mean()).backward()
    assert all(v.grad is None or torch.count_nonzero(v.grad)==0 for v in p.parameters())


def test_v1_state_cannot_silently_load_as_v2():
    old=policy(StateResidualAction63Policy);new=policy(NormalizedStateResidualAction63Policy)
    with pytest.raises(RuntimeError,match='hidden_norm'):
        new.load_state_dict(old.state_dict(),strict=True)
    with pytest.raises(ValueError,match='parameter groups'):
        new.optimizer.load_state_dict(old.optimizer.state_dict())


def test_v2_ppo_checkpoint_retains_optimizer_groups_and_next_update(tmp_path):
    import gymnasium as gym
    from stable_baselines3 import PPO
    from soku_rl.rl.takeover_training import save_bundle,restore_bundle
    class Toy(gym.Env):
        observation_space=spaces.Box(-np.inf,np.inf,(1481,),np.float32)
        action_space=spaces.Discrete(63)
        def reset(self,seed=None,options=None):
            super().reset(seed=seed);self.t=0;return observations()[1].numpy(),{}
        def step(self,a):
            self.t+=1;return observations()[1].numpy(),float(a==INDEX['5A']),self.t==4,False,{}
    m=PPO(NormalizedStateResidualAction63Policy,Toy(),seed=17,n_steps=8,batch_size=4,n_epochs=2,device='cpu',
        policy_kwargs=dict(net_arch=[128,128],features_extractor_class=DangerTokenFeatures,
            features_extractor_kwargs=dict(special_slots=0,combat_state=True,current_only=True)))
    m.learn(16);bc=ActorBC(m,.1,.001)
    x=observations();y=torch.tensor([INDEX['5A'],INDEX['5A'],INDEX['5move'],INDEX['5B']])
    bc.step(x,y,sample_weights=[10.]*4)
    path=save_bundle(tmp_path/'v2',m,bc,dict(phase='PPO_THEN_BC_COMPLETE'),NORMALIZED_CONTRACT)
    other,ob,_=restore_bundle(path,Toy(),'cpu',NORMALIZED_CONTRACT,.1,.001,
        model_loader=lambda path,env,device:PPO.load(path,env=env,device=device))
    assert type(other.policy) is NormalizedStateResidualAction63Policy
    assert [g['eps'] for g in other.policy.optimizer.param_groups]==[1e-5,1e-8]
    assert tree_equal(m.policy.optimizer.state_dict(),other.policy.optimizer.state_dict())
    bc.step(x,y,sample_weights=[10.]*4);ob.step(x,y,sample_weights=[10.]*4)
    assert tree_equal(m.policy.state_dict(),other.policy.state_dict())
    assert tree_equal(bc.optimizer.state_dict(),ob.optimizer.state_dict())
