"""Teacher-disabled path has ordinary PPO gradients and no expert queries."""
import copy
import gymnasium as gym
import pytest
import torch
from soku_rl.rl.command_supervision import StudentTeacherPPO
from soku_rl.rl.takeover_training import ActorBC
from soku_rl.rl.ppo_audit import PurePPOAudit
from soku_rl.rl.source_training import actor_hash,critic_state


def test_pure_ppo_updates_without_bc_or_labels(monkeypatch):
    torch.set_num_threads(2)
    model=StudentTeacherPPO('MlpPolicy',gym.make('CartPole-v1'),seed=7,
        n_steps=8,batch_size=4,n_epochs=2,device='cpu',policy_kwargs=dict(net_arch=[8]))
    audit=PurePPOAudit();bc=ActorBC(model,0.,.001)
    model.command_supervision=audit,bc
    audit.cycle_start_actor=actor_hash(model.policy)
    audit.cycle_start_critic=critic_state(model.policy)
    optimizer=copy.deepcopy(bc.optimizer.state_dict())
    def forbidden(*args,**kwargs):raise AssertionError('BC must not execute')
    monkeypatch.setattr(bc,'step',forbidden)
    model.learn(8)
    assert audit.completed_rollouts==1 and audit.samples==[]
    assert audit.updates[0]['ppo_actor_changed'] and audit.updates[0]['ppo_critic_changed']
    assert audit.report()['teacher_queries']==0 and bc.updates==0
    assert bc.optimizer.state_dict()==optimizer
    restored=PurePPOAudit();restored.restore_state(audit.save_state())
    assert restored.completed_rollouts==1
    with pytest.raises(ValueError):restored.restore_state(dict(mode='teacher',completed_rollouts=1))


def test_nonzero_bc_state_is_rejected():
    from types import SimpleNamespace
    with pytest.raises(RuntimeError,match='no BC updates'):
        PurePPOAudit().finish_rollout(None,SimpleNamespace(coefficient=.1,updates=0),{})
