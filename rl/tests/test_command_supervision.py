"""Synthetic policy/source tests; native proof is a separate opt-in smoke run."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.logger import configure

from soku_rl.rl.command_supervision import StudentCommandTeacher,StudentTeacherPPO
from soku_rl.rl.takeover_training import ActorBC
from soku_rl.rl.storage import PackedObservation
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.intent_commands import IntentController
from soku_rl.policy.god.command_intents import SourceCommandCompiler,IntentSourceTeacher
from test_teacher_continuous import teacher,packet,install_decision


def supervisor():
    actor=teacher()
    spec=dict(script='01_marisa_main.ai',instruction_limit=200000)
    return StudentCommandTeacher(actor.package,spec,actor.interface,seed=17,batch_size=4),actor


class Env(gym.Env):
    observation_space=gym.spaces.Box(-1,1,(3,),np.float32)
    action_space=gym.spaces.Discrete(155)
    def reset(self,*,seed=None,options=None):return np.zeros(3,np.float32),{}
    def step(self,a):return np.zeros(3,np.float32),0.,False,False,{}


def test_all_valid_rows_are_trained_after_ppo_not_four_per_episode(tmp_path):
    env=DummyVecEnv([Env,Env]);guide,_=supervisor()
    model=StudentTeacherPPO('MlpPolicy',env,n_steps=16,batch_size=32,n_epochs=1,seed=7,device='cpu')
    model.set_logger(configure(str(tmp_path),[]))
    bc=ActorBC(model,.5,.1);model.command_supervision=guide,bc
    initial=parameter_hash(model.policy)
    class Collect(BaseCallback):
        def _on_rollout_start(self):
            self.before=parameter_hash(self.model.policy)
        def _on_step(self):
            assert parameter_hash(self.model.policy)==self.before
            for lane in (0,1):
                guide.samples.append(dict(observation=PackedObservation.pack(self.model._last_obs[lane]),action=42))
            return True
    try:
        model.learn(64,callback=Collect())
        assert len(guide.updates)==2 and bc.updates==16
        assert all(u['rows']==32 and u['bc_updates']==8 and u['sample_presentations']==32 for u in guide.updates)
        assert all(u['after_bc']['nll']<u['after_ppo']['nll'] for u in guide.updates)
        assert parameter_hash(model.policy)!=initial and not guide.samples
        # BC must not touch value-only heads (the normal PPO may update them).
        value_before=[p.detach().clone() for p in model.policy.value_net.parameters()]
        bc.step(torch.zeros((4,3)),torch.full((4,),42))
        assert all(torch.equal(a,b) for a,b in zip(value_before,model.policy.value_net.parameters()))
        model.save(tmp_path/'model')
        loaded=StudentTeacherPPO.load(tmp_path/'model.zip',env=env,device='cpu')
        assert not hasattr(loaded,'command_supervision')
        assert parameter_hash(loaded.policy)==parameter_hash(model.policy)
    finally:
        env.close()


def test_state_restore_keeps_counts_but_never_old_coroutines_or_partial_samples():
    guide,_=supervisor();guide.counts['decision_queries']=100;guide.episodes[1]=3
    guide.completed_rollouts=5;guide.samples=[dict(action=3)]
    state=guide.save_state();other,_=supervisor();other.restore_state(state)
    assert other.counts==guide.counts and other.episodes==guide.episodes
    assert other.completed_rollouts==5 and not other.samples and not other.actors
    assert state['discarded_partial_labels']==1
    state['epochs']=2
    with pytest.raises(ValueError,match='contract'):other.restore_state(state)


def test_queries_capture_predecision_obs_and_rejecting_student_never_gets_teacher_control(monkeypatch):
    guide,old=supervisor()
    def factory(*args,**kwargs):
        actor=IntentSourceTeacher(*args,**kwargs)
        install_decision(actor,b'key_reset();lvr236(ACT_B)')
        return actor
    monkeypatch.setattr('soku_rl.rl.command_supervision.IntentSourceTeacher',factory)
    controller=IntentController(SourceCommandCompiler(old.package))
    view=SimpleNamespace(current=[packet(0)],controllers=[controller],venv=SimpleNamespace(
        players={0:0},reset_infos=[dict(segment=1)]))
    obs=np.asarray([[1.,2.,3.]],np.float32)
    student=next(i for i,c in enumerate(controller.catalog) if c['name']=='4move')
    submitted=np.array([student]);guide.begin_decision(view,submitted,obs)
    assert guide.counts['decision_queries']==guide.counts['valid_labels']==1
    assert guide.samples[0]['context']['label_source']=='teacher_advice'
    assert controller.catalog[guide.samples[0]['action']]['name']=='236B'
    assert np.array_equal(submitted,[student]) and controller.execution is None
    assert guide.actors[0].runner is None  # rejected plan invalidated immediately
    assert not guide.trusted[0]
    obs[:]=99
    assert np.array_equal(guide.samples[0]['observation'].unpack(),[1,2,3])


def test_zero_labels_means_zero_bc_updates_not_neutral_targets(tmp_path):
    env=DummyVecEnv([Env]);guide,_=supervisor()
    model=StudentTeacherPPO('MlpPolicy',env,n_steps=4,batch_size=4,n_epochs=1,seed=8,device='cpu')
    model.set_logger(configure(str(tmp_path),[]));bc=ActorBC(model,.1,.001)
    guide.finish_rollout(model,bc,dict(rows=0))
    assert bc.updates==0 and guide.updates[0]['rows']==0
    env.close()
