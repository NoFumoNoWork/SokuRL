"""Each fresh label exactly once after PPO; no replay draw or silent KL truncation."""
import copy

import numpy as np
import pytest
import torch
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.logger import configure

from test_shadow_dagger import guide,Env
from soku_rl.rl.command_supervision import StudentTeacherPPO
from soku_rl.rl.storage import PackedObservation
from soku_rl.rl.takeover_training import ActorBC
from soku_rl.rl.source_training import tree_equal,critic_state


def setup(tmp_path,limit=.1):
    g=guide(bc_schedule='fresh_once',max_bc_steps=1,max_kl=limit)
    env=DummyVecEnv([Env])
    model=StudentTeacherPPO('MlpPolicy',env,n_steps=4,batch_size=4,n_epochs=1,seed=7,device='cpu')
    model.set_logger(configure(str(tmp_path),[]))
    bc=ActorBC(model,1.,.001)
    g.probes=[PackedObservation.pack(np.zeros(3,np.float32))]
    g.samples=[dict(observation=g.probes[0],action=i*4,
        context=dict(teacher_command=str(i),actor_source='student',label_source='STUDENT_STATE_DAGGER'))
        for i in range(17)]
    g.replay=[dict(g.samples[0],action=600)]
    return g,env,model,bc


def test_all_fresh_once_tail_batch_no_replay_and_no_fixed_step_cap(tmp_path):
    g,env,model,bc=setup(tmp_path)
    seen=[];original=bc.step
    def step(x,y,**kwargs):
        seen.extend(y.tolist());return original(x,y,**kwargs)
    bc.step=step
    critic=critic_state(model.policy);adam=copy.deepcopy(model.policy.optimizer.state_dict())
    try:
        r=g.finish_rollout(model,bc,g.metrics(model))
        assert r['fresh_epoch_complete'] and r['bc_schedule']=='fresh_once'
        assert r['bc_updates']==5 and r['sample_presentations']==17
        assert [s['rows'] for s in r['steps']]==[4,4,4,4,1]
        assert sorted(seen)==list(range(0,68,4)) and 600 not in seen
        assert sorted(r['fresh_indices_used'])==list(range(17))
        assert not g.samples and g.completed_rollouts==1
        assert tree_equal(critic,critic_state(model.policy))
        assert tree_equal(adam,model.policy.optimizer.state_dict())
    finally:env.close()


def test_kl_violation_is_explicit_block_and_whole_bc_phase_rollback(tmp_path):
    g,env,model,bc=setup(tmp_path,limit=1e-15)
    before=copy.deepcopy(model.policy.state_dict())
    try:
        with pytest.raises(RuntimeError,match='BLOCKED: fresh BC epoch incomplete'):
            g.finish_rollout(model,bc,g.metrics(model))
        assert tree_equal(before,model.policy.state_dict()) and bc.updates==0
        assert len(g.samples)==17 and g.completed_rollouts==0
        assert g.updates[-1]['phase_rolled_back']
        assert not g.updates[-1]['fresh_epoch_complete']
        assert g.updates[-1]['sample_presentations']==0
    finally:env.close()


def test_schedule_is_part_of_resume_contract():
    old=guide().save_state();fresh=guide(bc_schedule='fresh_once')
    with pytest.raises(ValueError,match='contract mismatch'):fresh.restore_state(old)
    state=fresh.save_state();fresh.restore_state(state)
    assert state['dagger_contract']['max_bc_steps'] is None


def test_real_ppo_train_finishes_before_fresh_bc(tmp_path):
    g,env,model,bc=setup(tmp_path)
    seen=[];original=bc.step
    def step(x,y,**kwargs):
        assert model._n_updates>0 and model.rollout_buffer.full
        seen.extend(y.tolist());return original(x,y,**kwargs)
    bc.step=step;model.command_supervision=g,bc
    try:
        model.learn(4)
        assert len(seen)==17 and g.completed_rollouts==1
        assert g.updates[0]['fresh_epoch_complete']
    finally:env.close()


def test_missing_fixed_probe_blocks_instead_of_skipping_fresh_labels(tmp_path):
    g,env,model,bc=setup(tmp_path);g.probes=[]
    try:
        with pytest.raises(RuntimeError,match='BLOCKED: fresh BC epoch incomplete'):
            g.finish_rollout(model,bc,g.metrics(model))
        assert len(g.samples)==17 and not bc.updates
    finally:env.close()


def test_action63_selects_fresh_epoch_by_default():
    from soku_rl.rl.action63_teacher import Action63DAgger
    from test_teacher_continuous import teacher
    t=teacher();g=Action63DAgger(t.package,dict(script=t.script,instruction_limit=200000),t.interface,seed=17)
    assert g.bc_schedule=='fresh_once'
    assert g.save_state()['source_label_compatibility']==3
