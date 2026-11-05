import copy,json,gzip
from pathlib import Path
import numpy as np
import torch
from stable_baselines3.common.callbacks import CallbackList
from test_recurrent_action63 import model,obs
from test_bounded_ppo_reference import fixture
from soku_rl.rl.transition_phase_audit import TransitionPhaseAudit,FrozenContextWriter
from soku_rl.rl.combat_branch_bc import ActualRecurrentHistory
from soku_rl.rl.frame_decisions import NativeDurationCallback
from soku_rl.rl.reference_retention import same_state
from soku_rl.rl.ppo import parameter_hash


def test_real_ppo_reference_phase_audit_and_lstm(tmp_path):
    from dataclasses import replace
    from soku_rl.rl.ppo_reference import BoundedReference
    m,data,cfg,_=fixture(tmp_path);ref=BoundedReference(m,data,replace(cfg,hold_native_frames=1000))
    history=ActualRecurrentHistory();audit=TransitionPhaseAudit(tmp_path/'audit',checkpoints={0,1})
    callbacks=CallbackList([NativeDurationCallback(),history,audit])
    for cycle in (0,1):
        ref.prepare_cycle(cycle*32);audit.begin(m,cycle,history)
        m.learn(m.n_steps*m.n_envs,callback=callbacks,reset_num_timesteps=False);audit.after_ppo(m)
        adam=copy.deepcopy(m.policy.optimizer.state_dict());ref.update((cycle+1)*32)
        history.refresh(m);audit.after_reference(m,history)
        assert same_state(adam,m.policy.optimizer.state_dict())
    rows=json.loads((tmp_path/'audit/records.json').read_text())
    assert len(rows)==2
    assert rows[0]['ppo_adam_parameter_change']['actor_only']['delta_l2']>0
    assert rows[0]['reference_sgd_parameter_change']['critic_only']['delta_l2']==0
    assert rows[0]['reference_sgd_parameter_change']['actor_only']['delta_l2']>0
    assert rows[0]['rebuilt_lstm_max_error']<=3e-5
    for row in rows:assert row['pre_value_reconstruction_max_error']<=3e-5


def test_source_only_ablation_uses_same_labels_and_never_soft_updates(tmp_path):
    from soku_rl.rl.ppo_reference import BoundedReference
    m,data,cfg,_=fixture(tmp_path);ref=BoundedReference(m,data,cfg,neighbors_enabled=False)
    ref.prepare_cycle(0);result=ref.update(1)
    assert all(row['kind']=='recorded_source' for row in result['rows'])
    assert not ref.identity['neighbors_enabled']


def test_frozen_writer_copies_existing_events_without_policy_changes(tmp_path):
    m=model();before=parameter_hash(m.policy);writer=FrozenContextWriter(tmp_path/'game-000',m)
    event=dict(kind='HIT_RESOLUTION',frame=4)
    writer.append(np.stack([obs()]),np.array([5]),np.ones(1,bool),np.ones(1,bool),
        dict(frame=4,learner_seat=0,segment=1,decision_frame_infos=[dict(native_combat_events=[event])]))
    writer.close(dict(frame=4))
    assert parameter_hash(m.policy)==before
    with gzip.open(tmp_path/'game-000.jsonl.gz','rt') as f:row=json.loads(next(f))
    assert row['events']==[event]
    z=np.load(tmp_path/'game-000.npz');assert z['obs'].shape==(1,1481)
