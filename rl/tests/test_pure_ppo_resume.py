"""Completed pure PPO resumes Adam/counters, never old native history."""
import json,shutil
import numpy as np
import pytest
from test_recurrent_action63 import model
from soku_rl.rl.pure_ppo_resume import resume_completed_pure,ROOT
from soku_rl.rl.frame_decisions import NativeDurationCallback
from soku_rl.rl.source_training import tree_equal
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.settlement_labels import sha256


def parent(tmp_path):
    source=model();source.learn(8,callback=NativeDurationCallback())
    folder=tmp_path/'completed';folder.mkdir();source.save(folder/'final.zip')
    name='rl/src/soku_rl/rl/recurrent_action63.py';target=folder/'code'/name
    target.parent.mkdir(parents=True);shutil.copyfile(ROOT/name,target)
    (folder/'identity.json').write_text(json.dumps(dict(files={name:sha256(ROOT/name)})))
    settings={k:getattr(source,k) for k in ('learning_rate','n_steps','batch_size','n_epochs',
        'gamma','gae_lambda','ent_coef')}
    settings['clip_range']=float(source.clip_range(1))
    report=dict(status='PASS_BOUNDED_BC_TO_PPO',teacher_bc=False,teacher_controls_student=False,
        private_dll_restored=True,checkpoint_restore=True,checkpoint_sha256='protected',settings=settings,
        cumulative_training_games=50,ppo_updates=source._n_updates,student_transitions=source.num_timesteps,
        cycles=[dict(parameter_hash=parameter_hash(source.policy))])
    (folder/'report.json').write_text(json.dumps(report))
    return source,folder,report,settings


def test_completed_pure_resumes_exact_adam_and_fresh_rollout(tmp_path):
    source,folder,report,settings=parent(tmp_path)
    resumed,receipt=resume_completed_pure(folder,folder/'final.zip',source.get_env(),'protected',settings,50)
    assert parameter_hash(resumed.policy)==parameter_hash(source.policy)
    assert tree_equal(resumed.policy.optimizer.state_dict(),source.policy.optimizer.state_dict())
    assert (resumed.num_timesteps,resumed._n_updates)==(source.num_timesteps,source._n_updates)
    assert receipt['previous_completed_games']==50
    assert resumed._last_obs is None and resumed.rollout_buffer.pos==0
    assert np.all(resumed._last_episode_starts)
    assert all(not x.any() for x in (*resumed._last_lstm_states.pi,*resumed._last_lstm_states.vf))
    quantum=resumed.n_steps*resumed.n_envs
    resumed.learn(quantum,callback=NativeDurationCallback(),reset_num_timesteps=False)
    assert resumed.num_timesteps==source.num_timesteps+quantum and resumed._n_updates>source._n_updates
    assert parameter_hash(resumed.policy)!=parameter_hash(source.policy)


@pytest.mark.parametrize('change',[
    dict(status='TRAINING'),dict(teacher_bc=True),dict(teacher_controls_student=True),
    dict(key_retention={}),dict(ppo_updates=999),dict(checkpoint_sha256='wrong'),
    dict(settings={'n_steps':99}),dict(cumulative_training_games=199),
])
def test_unsafe_or_unmatched_source_is_rejected(tmp_path,change):
    source,folder,report,settings=parent(tmp_path);report.update(change)
    (folder/'report.json').write_text(json.dumps(report))
    with pytest.raises(ValueError):
        resume_completed_pure(folder,folder/'final.zip',source.get_env(),'protected',settings,50)
