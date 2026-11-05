import copy,json
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pytest
import torch
from test_recurrent_action63 import model,obs
from test_pure_ppo_resume import parent
from soku_rl.rl.ppo_reference import BoundedReference,ReferenceConfig,validate_joint,PROTECTED
from soku_rl.rl.reference_retention import KeyReference,same_state
from soku_rl.rl.frame_decisions import NativeDurationCallback
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.pure_ppo_resume import resume_completed_pure
from soku_rl.rl.settlement_labels import sha256
from soku_rl.rl.combat_branch_bc import GROUPS
from soku_rl.policy.action63 import INDEX

def fixture(tmp_path,m=None):
    bank=tmp_path/'bank';bank.mkdir()
    actions=[INDEX['5A'],INDEX['6A'],INDEX['2A']];targets=np.eye(63,dtype=bool)[actions*2]
    np.savez(bank/'train.npz',keys=np.zeros((6,532),np.float32),gates=np.zeros((6,8),np.int32),
        targets=targets,frame=np.array([0,12,24]*2),seat=np.zeros(6,np.int8),
        group=np.array(list(GROUPS)*2),chain=np.array(['c0','c1','c2']*2),game=np.repeat([0,1],3))
    (bank/'report.json').write_text(json.dumps(dict(status='PASS_OFFLINE_RETRIEVAL_MEASUREMENT',sealed_test_used=False,
        checkpoint_sha256=PROTECTED,selected=dict(train=['g0','g1']),radius=1)))
    def episodes(game):
        valid=np.zeros(8,bool);valid[[0,3,6]]=True;acceptable=np.zeros((8,63),bool);acceptable[[0,3,6],actions]=True
        a=np.zeros(8,np.int64);a[[0,3,6]]=actions
        yield dict(game_id=game,phase=0,seat=0,obs=np.stack([obs()]*8),actions=a,valid=valid,
            acceptable_actions=acceptable,branch_masks={g:np.arange(8)==i for g,i in zip(GROUPS,[0,3,6])})
    data=SimpleNamespace(train=['g0','g1'],episodes=episodes,reference_identity={'fixture':1})
    cfg=ReferenceConfig(str(bank),sha256(bank/'train.npz'),window=4,max_labels=2,hold_native_frames=10,decay_native_frames=20)
    m=m or model();reference=BoundedReference(m,data,cfg)
    return m,data,cfg,reference

def test_bounded_updates_preserve_ppo_and_critic_and_cover_all_groups(tmp_path):
    m,data,cfg,ref=fixture(tmp_path);m.learn(8,callback=NativeDurationCallback())
    groups=[]
    for frames in [1,2,3]:
        before=copy.deepcopy(m.policy.state_dict());adam=copy.deepcopy(m.policy.optimizer.state_dict())
        counters=(m.num_timesteps,m._n_updates,m.rollout_buffer.pos,m.rollout_buffer.full)
        result=ref.update(frames);groups.append(result['group'])
        assert result['labels']<=cfg.max_labels and 1<=result['updates']<=2
        assert result['after']['source_nll']<result['before']['source_nll']
        assert any(not torch.equal(v,m.policy.state_dict()[k]) for k,v in before.items() if k.startswith('action_net.'))
        assert same_state(adam,m.policy.optimizer.state_dict())
        assert counters==(m.num_timesteps,m._n_updates,m.rollout_buffer.pos,m.rollout_buffer.full)
        for k,v in before.items():
            if k.startswith(('value_net.','lstm_critic.','mlp_extractor.value_net.')):assert torch.equal(v,m.policy.state_dict()[k])
    assert groups==list(GROUPS)

def test_schedule_zero_does_no_sampling_and_never_restarts(tmp_path,monkeypatch):
    m,data,cfg,ref=fixture(tmp_path)
    assert [cfg.factor(n) for n in [0,10,20,30,100]]==[1,1,.5,0,0]
    monkeypatch.setattr(ref,'_sample',lambda *a:pytest.fail('No data work after decay completes'))
    before=parameter_hash(m.policy);result=ref.update(30)
    assert result['updates']==result['labels']==0 and parameter_hash(m.policy)==before
    with pytest.raises(ValueError):ref.update(29)
    with pytest.raises(ValueError):ref.update(31.5)

def test_selected_node_targets_exclude_current_game_other_group_and_distant_neighbors(tmp_path):
    m,data,cfg,ref=fixture(tmp_path);ep=next(data.episodes('g0'))
    q,audit=ref.reference.targets_at(ep,np.array([0,3,6]))
    assert audit['supported']==3
    np.testing.assert_array_equal(q>0,ep['acceptable_actions'][[0,3,6]])
    with pytest.raises(ValueError):ref.reference.targets_at(ep,np.array([1]))
    ref.reference.report['radius']=-1
    q,audit=ref.reference.targets_at(ep,np.array([0]));assert not q.any() and audit['supported']==0

def test_joint_resume_is_exact_for_next_reference_update(tmp_path):
    m,data,cfg,ref=fixture(tmp_path);m.learn(8,callback=NativeDurationCallback());ref.update(1)
    folder=tmp_path/'joint';folder.mkdir();m.save(folder/'final.zip');ref.save(folder,'final')
    restored=model();restored.policy.load_state_dict(m.policy.state_dict());restored.num_timesteps=m.num_timesteps;restored._n_updates=m._n_updates
    other=BoundedReference(restored,data,cfg);other.restore(folder)
    assert other.frames_seen==ref.frames_seen and other.cycles==ref.cycles
    first=ref.update(2);second=other.update(2)
    assert (first['game'],first['group'],first['indices'])==(second['game'],second['group'],second['indices'])
    assert parameter_hash(m.policy)==parameter_hash(restored.policy)
    with (folder/'final-reference.pt').open('ab') as f:f.write(b'corruption')
    with pytest.raises(ValueError):validate_joint(folder,ref.identity)

def test_completed_reference_stage_requires_matching_joint_objective(tmp_path):
    source,folder,report,settings=parent(tmp_path)
    _,data,cfg,ref=fixture(tmp_path,source);ref.update(1);source.save(folder/'final.zip');ref.save(folder,'final')
    report.update(status='PASS_BOUNDED_REFERENCE_PPO',teacher_bc=True,reference_retention=ref.identity,
        cycles=[dict(parameter_hash=parameter_hash(source.policy))])
    (folder/'report.json').write_text(json.dumps(report))
    resumed,receipt=resume_completed_pure(folder,folder/'final.zip',source.get_env(),'protected',settings,50,reference_identity=ref.identity)
    assert parameter_hash(resumed.policy)==parameter_hash(source.policy)
    assert same_state(resumed.policy.optimizer.state_dict(),source.policy.optimizer.state_dict())
    assert not resumed.rollout_buffer.full and resumed._last_obs is None
    other=BoundedReference(resumed,data,cfg);other.restore(folder);assert other.cycles==ref.cycles
    previous_updates=resumed._n_updates
    resumed.learn(resumed.n_steps*resumed.n_envs,callback=NativeDurationCallback(),reset_num_timesteps=False)
    assert resumed._n_updates>previous_updates
    assert other.update(2)['updates']<=2
    with pytest.raises(ValueError):resume_completed_pure(folder,folder/'final.zip',source.get_env(),'protected',settings,50)


def test_reference_300_cap_requires_explicit_extension_and_lane_headroom(tmp_path):
    source,folder,report,settings=parent(tmp_path)
    _,data,cfg,ref=fixture(tmp_path,source);ref.update(1);source.save(folder/'final.zip');ref.save(folder,'final')
    report.update(status='PASS_BOUNDED_REFERENCE_PPO',teacher_bc=True,reference_retention=ref.identity,
        cumulative_training_games=249,cycles=[dict(parameter_hash=parameter_hash(source.policy))])
    (folder/'report.json').write_text(json.dumps(report))
    with pytest.raises(ValueError):
        resume_completed_pure(folder,folder/'final.zip',source.get_env(),'protected',settings,50,reference_identity=ref.identity)
    restored,receipt=resume_completed_pure(folder,folder/'final.zip',source.get_env(),'protected',settings,50,
        reference_identity=ref.identity,training_game_cap=300)
    assert receipt['training_game_cap']==300 and receipt['previous_completed_games']==249
    assert same_state(restored.policy.optimizer.state_dict(),source.policy.optimizer.state_dict())
    other=BoundedReference(restored,data,cfg);other.restore(folder)
    assert other.cycles==ref.cycles and other.frames_seen==ref.frames_seen
    for requested,cap in ((51,300),(50,301)):
        with pytest.raises(ValueError):
            resume_completed_pure(folder,folder/'final.zip',source.get_env(),'protected',settings,requested,
                reference_identity=ref.identity,training_game_cap=cap)

def test_reject_bad_budget_and_bank_identity(tmp_path):
    m,data,cfg,ref=fixture(tmp_path)
    from dataclasses import replace
    for change in [dict(max_labels=0),dict(max_labels=65),dict(window=0),dict(decay_native_frames=0),dict(source_weights={'decision':1}),dict(max_source_updates=9),dict(drift_tolerance=-1)]:
        with pytest.raises(ValueError):replace(cfg,**change)
    with pytest.raises(ValueError):BoundedReference(m,data,replace(cfg,bank_sha256='f'*64))


def test_prepared_same_node_drift_repair_is_bounded_and_never_rolls_back(tmp_path):
    from dataclasses import replace
    m,data,cfg,_=fixture(tmp_path);ref=BoundedReference(m,data,replace(cfg,max_source_updates=3))
    prepared=ref.prepare_cycle(0)
    # Deterministic adverse Actor perturbation tests the controller, not PPO efficacy.
    with torch.no_grad():m.policy.action_net.bias[INDEX['5A']]-=.5
    result=ref.update(1)
    assert result['before_ppo']==prepared['before_ppo']
    assert result['recovery']['ppo_nll_delta']>0
    assert result['updates']<=4 and result['recovery']['source_update_cap']==3
    assert result['recovery']['recovered_nll']>0 and not result['recovery']['met']
    assert result['parameter_changes']['ppo_actor_delta_l2']==pytest.approx(.5,abs=1e-6)
    assert result['after']['source_nll']>result['before_ppo']['source_nll']
    assert ref.pending is None


def test_prepare_does_not_change_policy_or_rng_and_satisfied_target_stops_early(tmp_path):
    from dataclasses import replace
    m,data,cfg,_=fixture(tmp_path);ref=BoundedReference(m,data,replace(cfg,max_source_updates=6))
    before=parameter_hash(m.policy);rng=torch.get_rng_state().clone();ref.prepare_cycle(0)
    assert parameter_hash(m.policy)==before and torch.equal(rng,torch.get_rng_state())
    result=ref.update(1)
    assert result['updates']==2 and result['recovery']['met']
    assert result['parameter_changes']['ppo_actor_delta_l2']==0
    assert result['parameter_changes']['reference_actor_delta_l2']>0


def test_partial_tail_preparation_requires_explicit_cancel_before_joint_save(tmp_path):
    m,data,cfg,ref=fixture(tmp_path);ref.prepare_cycle(0)
    folder=tmp_path/'partial';folder.mkdir();m.save(folder/'final.zip')
    with pytest.raises(RuntimeError,match='cancel'):ref.save(folder,'final')
    result=ref.cancel_pending('PARTIAL_QUOTA_TAIL_NO_REFERENCE_UPDATE');ref.advance(4)
    assert result['updates']==0 and result['prepared_nodes_discarded']
    assert ref.cycles==ref.labels_seen==0
    ref.save(folder,'final')


def test_fading_reference_relaxes_repair_target_without_changing_ppo(tmp_path):
    m,data,cfg,ref=fixture(tmp_path);ref.prepare_cycle(0)
    with torch.no_grad():m.policy.action_net.bias[INDEX['5A']]-=.5
    result=ref.update(20)
    assert result['factor']==.5
    old=result['before_ppo']['source_nll'];post=result['before']['source_nll']
    assert result['recovery']['target_nll']==pytest.approx(post-.5*max(0,post-old-cfg.drift_tolerance))


def test_fading_to_zero_discards_preparation_without_weight_updates(tmp_path):
    m,data,cfg,ref=fixture(tmp_path);ref.prepare_cycle(0);before=parameter_hash(m.policy)
    result=ref.update(30)
    assert result['updates']==0 and ref.pending is None and ref.labels_seen==0
    assert parameter_hash(m.policy)==before


def test_explicit_freeze_keeps_strength_after_old_cutoff_and_joint_identity(tmp_path):
    m,data,cfg,ref=fixture(tmp_path);ref.advance(20)
    before=parameter_hash(m.policy);adam=copy.deepcopy(m.policy.optimizer.state_dict())
    ref.freeze_strength(.5,20)
    assert ref.factor(20)==ref.factor(1000000)==.5
    assert cfg.factor(1000000)==0 and parameter_hash(m.policy)==before
    assert same_state(adam,m.policy.optimizer.state_dict()) and ref.frames_seen==20
    prepared=ref.prepare_cycle(100);result=ref.update(101)
    assert prepared['labels']>0 and result['factor']==.5 and result['updates']>0
    folder=tmp_path/'fixed';folder.mkdir();m.save(folder/'final.zip');ref.save(folder,'final')
    restored=model();restored.policy.load_state_dict(m.policy.state_dict())
    restored.num_timesteps=m.num_timesteps;restored._n_updates=m._n_updates
    other=BoundedReference(restored,data,cfg)
    with pytest.raises(ValueError):other.restore(folder)
    other.freeze_strength(.5,20);other.restore(folder)
    assert other.frames_seen==101 and other.factor(1000000)==.5
    assert same_state(other.bc.optimizer.state_dict(),ref.bc.optimizer.state_dict())
    assert other.rng.bit_generator.state==ref.rng.bit_generator.state
    with pytest.raises(ValueError):other.freeze_strength(.5,20)

@pytest.mark.parametrize('factor,origin',[(0,30),(.6,20),(float('nan'),20),(-1,20),(2,20),(.5,-1)])
def test_freeze_rejects_untrusted_source_strength(tmp_path,factor,origin):
    _,_,_,ref=fixture(tmp_path)
    with pytest.raises(ValueError):ref.freeze_strength(factor,origin)


def test_completed_fixed_stage_preserves_objective_Adam_and_reference(tmp_path):
    source,folder,report,settings=parent(tmp_path)
    _,data,cfg,ref=fixture(tmp_path,source);ref.freeze_strength(.5,20);ref.update(100)
    source.save(folder/'final.zip');ref.save(folder,'final')
    report.update(status='PASS_BOUNDED_REFERENCE_PPO',teacher_bc=True,reference_retention=ref.identity,
        cycles=[dict(parameter_hash=parameter_hash(source.policy))])
    (folder/'report.json').write_text(json.dumps(report))
    resumed,receipt=resume_completed_pure(folder,folder/'final.zip',source.get_env(),'protected',settings,50,reference_identity=ref.identity)
    other=BoundedReference(resumed,data,cfg);other.freeze_strength(.5,20);other.restore(folder)
    assert receipt['adam_state_exact'] and other.factor(1000000)==.5
    assert other.frames_seen==100 and same_state(other.bc.optimizer.state_dict(),ref.bc.optimizer.state_dict())


def test_window_coverage_adds_true_labels_preserving_primary_nodes_chronology_and_rng(tmp_path):
    m,data,cfg,ref=fixture(tmp_path)
    other=BoundedReference(m,data,cfg,reference=ref.reference);other.expand_window_supervision()
    a=ref._sample('decision');b=other._sample('decision')
    assert a[0]['game_id']==b[0]['game_id'] and a[1:3]==b[1:3]
    assert set(a[3]).issubset(set(b[3])) and len(b[3])>len(a[3])
    assert b[0]['valid'][b[3]].all() and np.all(np.diff(b[3])>0)
    assert len(b[3])<=cfg.max_labels and other.rng.bit_generator.state==ref.rng.bit_generator.state
    assert not ('window_supervision' in ref.identity)
    before=copy.deepcopy(m.policy.optimizer.state_dict());other.prepare_cycle(0);result=other.update(1)
    assert sum(result['labels_per_group'].values())==result['labels']
    assert result['window_supervision']=='all_recorded_groups_v1'
    assert sum(v>0 for v in result['labels_per_group'].values())>1
    assert same_state(before,m.policy.optimizer.state_dict())
    folder=tmp_path/'coverage';folder.mkdir();m.save(folder/'final.zip');other.save(folder,'final')
    check=BoundedReference(m,data,cfg,reference=ref.reference)
    with pytest.raises(ValueError):check.restore(folder)
    check.expand_window_supervision();check.restore(folder)
    assert check.cycles==other.cycles and check.rng.bit_generator.state==other.rng.bit_generator.state
    with pytest.raises(ValueError):check.expand_window_supervision()


def test_window_coverage_rejects_unequal_group_coefficients(tmp_path):
    from dataclasses import replace
    m,data,cfg,ref=fixture(tmp_path)
    changed=replace(cfg,source_weights=dict(decision=.1,hit_combo=.2,guard_anchor=.1))
    other=BoundedReference(m,data,changed,reference=ref.reference)
    with pytest.raises(ValueError):other.expand_window_supervision()
