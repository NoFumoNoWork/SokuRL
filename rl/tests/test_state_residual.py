import copy
import numpy as np
import pytest
import torch
from gymnasium import spaces
from soku_rl.rl.action63 import Action63Policy,CHARACTER_INDEX,CONTROL_INDEX
from soku_rl.rl.state_residual import StateResidualAction63Policy
from soku_rl.rl.danger_tokens import DangerTokenFeatures,FIGHTER_WIDTH,NUMERIC
from soku_rl.policy.action63 import INDEX


def policy(cls):
    torch.set_num_threads(1);torch.manual_seed(17)
    return cls(spaces.Box(-np.inf,np.inf,(1481,),np.float32),spaces.Discrete(63),lambda _:3e-5,
        net_arch=[128,128],features_extractor_class=DangerTokenFeatures,
        features_extractor_kwargs=dict(special_slots=0,combat_state=True,current_only=True))


def observations():
    x=torch.zeros(4,1481)
    x[:,CHARACTER_INDEX]=torch.tensor([0,1,1,1])
    x[:,8]=torch.tensor([100.,200.,300.,400.])
    x[:,8+FIGHTER_WIDTH]=600.
    x[2,CONTROL_INDEX]=(INDEX['623B']+1)/63
    return x


def test_zero_residual_preserves_main_path_values_and_distributions():
    base=policy(Action63Policy);residual=policy(StateResidualAction63Policy);x=observations()
    for key,value in base.state_dict().items():assert torch.equal(value,residual.state_dict()[key])
    torch.testing.assert_close(base.get_distribution(x).distribution.probs,residual.get_distribution(x).distribution.probs,rtol=0,atol=0)
    torch.testing.assert_close(base.predict_values(x),residual.predict_values(x),rtol=0,atol=0)
    assert residual.state_branch.inputs(x).shape==(4,240)


def test_state_branch_has_no_transformer_dependency_and_excludes_danger(monkeypatch):
    p=policy(StateResidualAction63Policy);x=observations();before=p.state_branch.inputs(x)
    def forbidden(*args,**kwargs):raise AssertionError('State branch entered Transformer')
    monkeypatch.setattr(p.features_extractor,'forward',forbidden)
    p.state_branch(x)
    x[:,329:]=1
    torch.testing.assert_close(before,p.state_branch.inputs(x),rtol=0,atol=0)
    x[:,8]+=100
    assert not torch.equal(before,p.state_branch.inputs(x))


def test_residual_affects_actor_not_critic_and_mask_applies_last(tmp_path):
    p=policy(StateResidualAction63Policy);x=observations();values=p.predict_values(x).detach().clone()
    with torch.no_grad():p.state_branch.network[-1].bias[INDEX['6C']]=100
    probs=p.get_distribution(x).distribution.probs
    assert probs[0,INDEX['6C']]==0  # Reimu cannot use retained6C.
    assert probs[1,INDEX['6C']]>.99
    assert probs[2,INDEX['5move']]==1
    torch.testing.assert_close(values,p.predict_values(x),rtol=0,atol=0)
    actions,v,logp=p(x);vv,ll,_=p.evaluate_actions(x,actions)
    torch.testing.assert_close(v,vv);torch.testing.assert_close(logp,ll)
    p.save(tmp_path/'policy.pt');restored=StateResidualAction63Policy.load(tmp_path/'policy.pt',device='cpu')
    torch.testing.assert_close(probs,restored.get_distribution(x).distribution.probs,rtol=0,atol=0)


def test_optimizer_updates_branch_and_value_loss_does_not():
    p=policy(StateResidualAction63Policy);x=observations();params=list(p.state_branch.parameters())
    optimized={id(v) for g in p.optimizer.param_groups for v in g['params']}
    assert all(id(v) in optimized for v in params)
    p.predict_values(x).sum().backward()
    assert all(v.grad is None for v in params)
    p.optimizer.zero_grad(set_to_none=True)
    original=copy.deepcopy(p.state_branch.state_dict())
    for _ in range(3):
        loss=-p.get_distribution(x).log_prob(torch.tensor([INDEX['5A'],INDEX['5A'],INDEX['5move'],INDEX['5B']])).mean()
        loss.backward();p.optimizer.step();p.optimizer.zero_grad(set_to_none=True)
    assert not torch.equal(original['network.4.weight'],p.state_branch.state_dict()['network.4.weight'])
    assert not torch.equal(original['action_embedding.weight'],p.state_branch.action_embedding.weight)


@pytest.mark.parametrize('bad',[.5,-1,2048,float('nan')])
def test_unmapped_action_is_rejected(bad):
    p=policy(StateResidualAction63Policy);x=observations();x[0,8+len(NUMERIC)+1]=bad
    with pytest.raises(ValueError):p.state_branch(x)


def test_model_checkpoint_keeps_branch_optimizer_and_next_distribution(tmp_path):
    from stable_baselines3 import PPO
    import gymnasium as gym
    from soku_rl.rl.source_training import tree_equal
    class Toy(gym.Env):
        observation_space=spaces.Box(-np.inf,np.inf,(1481,),np.float32)
        action_space=spaces.Discrete(63)
        def reset(self,seed=None,options=None):
            super().reset(seed=seed);self.t=0
            return observations()[1].numpy(),{}
        def step(self,action):
            self.t+=1
            return observations()[1].numpy(),float(action==INDEX['5A']),self.t==4,False,{}
    model=PPO(StateResidualAction63Policy,Toy(),seed=17,n_steps=8,batch_size=4,n_epochs=2,device='cpu',
        policy_kwargs=dict(net_arch=[128,128],features_extractor_class=DangerTokenFeatures,
            features_extractor_kwargs=dict(special_slots=0,combat_state=True,current_only=True)))
    model.learn(16)
    model.save(tmp_path/'model')
    other=PPO.load(tmp_path/'model',env=Toy(),device='cpu')
    assert type(other.policy) is StateResidualAction63Policy
    assert tree_equal(model.policy.optimizer.state_dict(),other.policy.optimizer.state_dict())
    torch.testing.assert_close(model.policy.get_distribution(observations()).distribution.probs,
        other.policy.get_distribution(observations()).distribution.probs,rtol=0,atol=0)


def test_private_game_overrides_yaml_and_requires_matching_parent(tmp_path,monkeypatch):
    import train_action63 as trainer
    import runtime_storage
    monkeypatch.setattr(trainer,'ROOT',tmp_path)
    monkeypatch.setattr(runtime_storage,'STORAGE_ROOT',tmp_path/'external')
    game=tmp_path/'external/runtime-games/private/game';game.mkdir(parents=True)
    (game/'th123.exe').write_bytes(b'fixture')
    cfg=dict(runtime=dict(game_directory='original'))
    monkeypatch.setenv('SOKURL_GAME_DIR',str(game))
    trainer.route_private_game(cfg,game)
    assert cfg['runtime']['game_directory']==str(game.resolve())
    monkeypatch.setenv('SOKURL_GAME_DIR',str(tmp_path/'other'))
    with pytest.raises(ValueError,match='routes must agree'):trainer.route_private_game(cfg,game)


def test_teacher_bc_updates_residual_without_critic_or_ppo_adam_changes():
    from types import SimpleNamespace
    from soku_rl.rl.takeover_training import ActorBC
    from soku_rl.rl.source_training import critic_state,tree_equal
    from soku_rl.rl.online_teacher import actor_parameters
    p=policy(StateResidualAction63Policy);x=observations()
    y=torch.tensor([INDEX['6D'],INDEX['6D'],INDEX['5move'],INDEX['5A']])
    # Populate real PPO Adam moments before the independent BC phase.
    loss=-p.get_distribution(x).log_prob(y).mean()+p.predict_values(x).square().mean()
    loss.backward();p.optimizer.step();p.optimizer.zero_grad(set_to_none=True)
    adam=copy.deepcopy(p.optimizer.state_dict());critic=critic_state(p)
    before=copy.deepcopy(p.state_branch.state_dict())
    selected={id(v) for v in actor_parameters(p)}
    assert all(id(v) in selected for v in p.state_branch.parameters())
    assert len(selected)==len(actor_parameters(p))
    bc=ActorBC(SimpleNamespace(policy=p,max_grad_norm=.5,action_space=p.action_space),.1,.001)
    nll=-p.get_distribution(x).log_prob(y).mean().item()
    for _ in range(3):bc.step(x,y,sample_weights=[10.]*4)
    assert -p.get_distribution(x).log_prob(y).mean().item()<nll
    assert not tree_equal(before,p.state_branch.state_dict())
    assert tree_equal(adam,p.optimizer.state_dict())
    assert tree_equal(critic,critic_state(p))


def test_guided_residual_bundle_next_bc_update_is_identical(tmp_path):
    from soku_rl.rl.takeover_training import ActorBC,save_bundle,restore_bundle
    from soku_rl.rl.source_training import tree_equal
    from stable_baselines3 import PPO
    import gymnasium as gym
    class Toy(gym.Env):
        observation_space=spaces.Box(-np.inf,np.inf,(1481,),np.float32)
        action_space=spaces.Discrete(63)
        def reset(self,seed=None,options=None):
            super().reset(seed=seed);self.t=0;return observations()[1].numpy(),{}
        def step(self,a):
            self.t+=1;return observations()[1].numpy(),float(a==INDEX['5A']),self.t==4,False,{}
    m=PPO(StateResidualAction63Policy,Toy(),seed=17,n_steps=8,batch_size=4,n_epochs=2,device='cpu',
        policy_kwargs=dict(net_arch=[128,128],features_extractor_class=DangerTokenFeatures,
            features_extractor_kwargs=dict(special_slots=0,combat_state=True,current_only=True)))
    m.learn(8);bc=ActorBC(m,.1,.001)
    x=observations();y=torch.tensor([INDEX['5A'],INDEX['5A'],INDEX['5move'],INDEX['5B']])
    bc.step(x,y,sample_weights=[10.]*4)
    identity=dict(mode='guided_state_residual',attack_bc_weight=10.,reaction_bc_weight=10.)
    path=save_bundle(tmp_path/'bundle',m,bc,dict(phase='PPO_THEN_BC_COMPLETE'),identity)
    other,ob,_=restore_bundle(path,Toy(),'cpu',identity,.1,.001,
        model_loader=lambda path,env,device:PPO.load(path,env=env,device=device))
    bc.step(x,y,sample_weights=[10.]*4);ob.step(x,y,sample_weights=[10.]*4)
    assert tree_equal(m.policy.state_dict(),other.policy.state_dict())
    assert tree_equal(m.policy.optimizer.state_dict(),other.policy.optimizer.state_dict())
    assert tree_equal(bc.optimizer.state_dict(),ob.optimizer.state_dict())
