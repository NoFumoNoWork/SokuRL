import json
import shutil
import numpy as np
import pytest
import torch
from test_recurrent_action63 import model
from soku_rl.rl.guard_resume import ROOT,resume_completed_ppo,remaining_quota
from soku_rl.rl.combat_branch_bc import BranchBC
from soku_rl.rl.frame_decisions import NativeDurationCallback
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.settlement_labels import sha256
from soku_rl.rl.source_training import tree_equal


def completed(tmp_path):
    m=model();m.learn(8,callback=NativeDurationCallback())
    folder=tmp_path/'source';folder.mkdir();m.save(folder/'final.zip')
    dep='rl/src/soku_rl/rl/recurrent_action63.py';copy=folder/'code'/dep
    copy.parent.mkdir(parents=True);shutil.copyfile(ROOT/dep,copy)
    (folder/'identity.json').write_text(json.dumps(dict(files={dep:sha256(ROOT/dep)})))
    guard=BranchBC(m,coefficients=dict(decision=0,hit_combo=0,guard_anchor=.1))
    torch.save(dict(optimizer=guard.bc.optimizer.state_dict(),updates=3,history=[[]]),folder/'guard-state.pt')
    report=dict(status='PASS_BOUNDED_GUARD_ANCHORED_PPO',checkpoint_restore=True,private_dll_restored=True,
        teacher_controls_student=False,checkpoint_sha256='reference',guard_bc_coefficient=.1,guard_bc_learning_rate=.001,
        ppo_updates=m._n_updates,guard_bc_updates=3,cycles=[dict(parameter_hash=parameter_hash(m.policy))],training_games=[{},{}])
    (folder/'report.json').write_text(json.dumps(report))
    return m,folder,report


def test_completed_resume_retains_adam_and_counters_but_clears_native_history(tmp_path):
    source,folder,_=completed(tmp_path)
    restored,guard,receipt=resume_completed_ppo(folder,folder/'final.zip',source.get_env(),'reference')
    assert parameter_hash(restored.policy)==parameter_hash(source.policy)
    assert tree_equal(restored.policy.optimizer.state_dict(),source.policy.optimizer.state_dict())
    assert (restored.num_timesteps,restored._n_updates)==(source.num_timesteps,source._n_updates)
    assert guard['updates']==3 and receipt['previous_completed_games']==2
    assert restored._last_obs is None and np.all(restored._last_episode_starts)
    assert restored.rollout_buffer.pos==0 and not restored.rollout_buffer.full
    assert all(not v.any() for v in (*restored._last_lstm_states.pi,*restored._last_lstm_states.vf))
    old_updates=restored._n_updates;old=parameter_hash(restored.policy)
    restored.learn(8,callback=NativeDurationCallback(),reset_num_timesteps=False)
    assert restored._n_updates>old_updates and parameter_hash(restored.policy)!=old
    assert restored.num_timesteps>source.num_timesteps


def test_incomplete_or_changed_reference_cannot_resume(tmp_path):
    source,folder,report=completed(tmp_path)
    with pytest.raises(ValueError,match='reference changed'):
        resume_completed_ppo(folder,folder/'final.zip',source.get_env(),'different')
    report['status']='TRAINING_STUDENT_PPO'
    (folder/'report.json').write_text(json.dumps(report))
    with pytest.raises(ValueError,match='did not pass'):
        resume_completed_ppo(folder,folder/'final.zip',source.get_env(),'reference')


def test_budget_counts_prior_games_and_reserves_simultaneous_finish_headroom():
    assert remaining_quota(32,68)==68
    assert remaining_quota(1998,1)==1
    for previous,requested in [(1999,1),(32,1968),(-1,68),(32,0)]:
        with pytest.raises(ValueError):remaining_quota(previous,requested)


def test_reference_stage_cannot_silently_resume_as_guard_only(tmp_path):
    source,folder,report=completed(tmp_path)
    report['key_retention']={'schema':'recorded_key_reference_retention_v1'}
    (folder/'report.json').write_text(json.dumps(report))
    with pytest.raises(ValueError,match='joint optimizer/schedule resume'):
        resume_completed_ppo(folder,folder/'final.zip',source.get_env(),'reference')
