"""Teacher-owned inputs; exhaustive delayed BC on a single student's Actor."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from test_command_supervision import Env
from soku_rl.rl.selfplay_observer import SelfplayStudentObserver
from soku_rl.rl.takeover_training import ActorBC
from soku_rl.rl.ppo import parameter_hash
from soku_rl.policy.god.command_intents import intent_catalog


def test_predict_precedes_consumption_all_valid_rows_once_and_no_ppo_mutation(tmp_path):
    env=DummyVecEnv([Env]);model=PPO('MlpPolicy',env,n_steps=4,batch_size=4,device='cpu',seed=4)
    bc=ActorBC(model,.5,.1);observer=SelfplayStudentObserver(model,bc,out=tmp_path)
    try:
        before=parameter_hash(model.policy)
        critic=[p.detach().clone() for p in model.policy.value_net.parameters()]
        adam=model.policy.optimizer.state_dict()
        observer.begin_episode()
        x=np.zeros(3,np.float32)
        for f in range(0,44,4):
            context=dict(frame=f,seat=1,character=1)
            rng=torch.get_rng_state().clone()
            assert observer.predict(context,x) is None
            assert torch.equal(rng,torch.get_rng_state())
            assert observer.predict(dict(context,character=0),x) is None
            label=dict(context,valid=f!=12,action=10,available_frame=f+8,reason='EXACT')
            previous_updates=bc.updates;previous_hash=parameter_hash(model.policy)
            observer(label,x)
            assert bc.updates==previous_updates+int(label['valid'])
            assert (parameter_hash(model.policy)!=previous_hash)==label['valid']
            assert not observer.queue # update finished synchronously before the next prediction
        observer.predict(dict(frame=44,seat=1,character=1),x)
        observer.finish_episode()
        assert observer.counts['predictions']==12
        assert observer.counts['valid_labels']==10
        assert observer.counts['sample_presentations']==10
        assert observer.counts['unverified_tail']==1
        assert [u['sample_presentations'] for u in observer.updates]==[1]*10
        assert observer.counts['per_label_optimizer_updates']==10
        assert bc.updates==10 and observer.attack_labels==0 # movement-only is not discarded
        assert model.num_timesteps==model._n_updates==0
        assert parameter_hash(model.policy)!=before
        assert all(torch.equal(a,b) for a,b in zip(critic,model.policy.value_net.parameters()))
        assert model.policy.optimizer.state_dict()==adam
        state=observer.state();new=SelfplayStudentObserver(model,bc);new.restore(state)
        assert new.state()==state
    finally:env.close()


def test_missing_decision_alignment_and_ppo_changes_rejected():
    model=SimpleNamespace(num_timesteps=0,_n_updates=0,rollout_buffer=SimpleNamespace(pos=0,full=False))
    observer=SelfplayStudentObserver(model,None);observer.begin_episode()
    with pytest.raises(ValueError,match='pre-execution'):
        observer(dict(character=1,seat=0,frame=0,valid=False),np.zeros(3))
    model.num_timesteps=1
    with pytest.raises(RuntimeError,match='PPO changed'):observer.finish_episode()


def test_observer_cannot_silently_return_to_batched_updates():
    with pytest.raises(ValueError,match='batch_size=1'):SelfplayStudentObserver(None,None,batch_size=32)


def test_cli_rejects_batched_teacher_observer_before_game_or_config_access(monkeypatch):
    import train_cross_teaching
    monkeypatch.setattr('sys.argv',['train','--config','not-read.yaml','--observation','not-read.yaml',
        '--output','not-created','--mode','alternating','--teacher-observer','--live-teacher-frames','7200',
        '--bc-batch-size','32','--cycles','1','--decisions-per-cycle','256','--seed','1'])
    with pytest.raises(ValueError,match='each valid prediction'):train_cross_teaching.main()


@pytest.mark.parametrize('delays',[1,4])
def test_pure_neutral_mask_preserves_time_labels_and_next_immediate_update(tmp_path,delays):
    catalog=intent_catalog();neutral=next(i for i,e in enumerate(catalog) if e['name']=='5move')
    class ActionEnv(Env):
        from gymnasium import spaces
        action_space=spaces.Discrete(155*delays)
    env=DummyVecEnv([ActionEnv]);model=PPO('MlpPolicy',env,n_steps=4,batch_size=4,device='cpu',seed=4)
    bc=ActorBC(model,.5,.1);observer=SelfplayStudentObserver(model,bc,out=tmp_path,delays=delays)
    x=np.zeros(3,np.float32);observer.begin_episode();original=parameter_hash(model.policy)
    try:
        for delay in range(delays):
            context=dict(frame=4*delay,seat=0,character=1)
            observer.predict(context,x)
            label=dict(context,valid=True,action=neutral*delays+delay,available_frame=4*delay+4,reason='EXACT')
            observer(label,x)
            assert label['valid'] and parameter_hash(model.policy)==original
            assert bc.updates==0 and not observer.pending and not observer.queue
        # Neutral+D, continue, release, attack and other movement are NOT neutral.
        for j,name in enumerate(('5D','CONTINUE','RELEASE','5B','4move')):
            choice=next(i for i,e in enumerate(catalog) if e['name']==name)
            f=(delays+j)*4;context=dict(frame=f,seat=0,character=1)
            observer.predict(context,x)
            observer(dict(context,valid=True,action=choice*delays,available_frame=f+4,reason='EXACT'),x)
            assert bc.updates==j+1
        observer.finish_episode()
        assert observer.counts['source_valid_labels']==delays+5
        assert observer.valid_labels==bc.updates==5
        assert observer.counts['masked_pure_5move']==delays
        assert observer.counts['predictions']==delays+5
        import json
        rows=[json.loads(line) for line in (tmp_path/'observer-labels.jsonl').read_text().splitlines()]
        assert all(r['valid'] and not r['bc_eligible'] and r['bc_mask_reason']=='PURE_5MOVE' for r in rows[:delays])
        assert all(r['bc_eligible'] for r in rows[delays:])
        state=observer.state();restored=SelfplayStudentObserver(model,bc,delays=delays)
        restored.restore(state);assert restored.state()==state
    finally:env.close()


def test_observer_uses_one_student_ppo_inference_not_random_sample(monkeypatch,tmp_path):
    env=DummyVecEnv([Env]);model=PPO('MlpPolicy',env,n_steps=4,batch_size=4,device='cpu',seed=4)
    observer=SelfplayStudentObserver(model,ActorBC(model,.1,.001),out=tmp_path)
    chosen=next(i for i,e in enumerate(intent_catalog()) if e['name']=='623B')
    with torch.no_grad():
        model.policy.action_net.weight.zero_();model.policy.action_net.bias.fill_(-20)
        model.policy.action_net.bias[chosen]=20
    calls=[];original=model.policy.get_distribution
    def get_distribution(tensor):
        calls.append(tensor.clone());distribution=original(tensor)
        def no_sample():raise AssertionError('observer must use deterministic PPO mode')
        monkeypatch.setattr(distribution,'sample',no_sample)
        return distribution
    monkeypatch.setattr(model.policy,'get_distribution',get_distribution)
    try:
        observer.begin_episode();x=np.zeros(3,np.float32)
        for f in (0,4,8):
            observer.predict(dict(frame=f,seat=0,character=1),x)
            assert observer.pending[(0,f)][2]==chosen
        assert len(calls)==3 # exactly one Actor inference per decision
        observer.finish_episode()
    finally:env.close()


def test_student_ppo_rollout_actions_come_from_policy_not_uniform_rng(monkeypatch):
    selected=[]
    class RecordedEnv(Env):
        def step(self,a):selected.append(int(a));return super().step(a)
    env=DummyVecEnv([RecordedEnv]);model=PPO('MlpPolicy',env,n_steps=4,batch_size=4,n_epochs=1,device='cpu',seed=4)
    chosen=next(i for i,e in enumerate(intent_catalog()) if e['name']=='623B')
    with torch.no_grad():
        model.policy.action_net.weight.zero_();model.policy.action_net.bias.fill_(-80)
        model.policy.action_net.bias[chosen]=80
    def no_uniform_sample():raise AssertionError('uniform action-space sampling is forbidden')
    monkeypatch.setattr(model.action_space,'sample',no_uniform_sample)
    calls=[];forward=model.policy.forward
    def traced_forward(obs,deterministic=False):
        actions,values,log_prob=forward(obs,deterministic=deterministic)
        calls.extend(int(a) for a in actions.tolist())
        assert not deterministic # ordinary on-policy PPO contract
        return actions,values,log_prob
    monkeypatch.setattr(model.policy,'forward',traced_forward)
    try:
        model.learn(4)
        assert selected==calls==[chosen]*4
        assert model.rollout_buffer.actions.reshape(-1).tolist()==selected
    finally:env.close()


def test_old_observer_counts_are_preserved_and_filter_change_is_explicit():
    observer=SelfplayStudentObserver(None,None)
    old=dict(counts=dict(valid_labels=775,per_label_optimizer_updates=775),episode=1,attack_labels=47)
    observer.restore(old)
    assert observer.valid_labels==775 and observer.counts['source_valid_labels']==775
    assert observer.prior_unfiltered_valid_labels==775
    assert observer.prior_unverified_source_valid_labels==775
    old['label_filter']='unknown'
    with pytest.raises(ValueError,match='label filter'):observer.restore(old)


@pytest.mark.parametrize('extra,reason',[
    (dict(reason='CURRENT_DIRECTION_HOLD'),'UNPROVEN_FALLBACK_SOURCE'),
    (dict(reason='ORIGINAL_SOURCE_ENTRY',input_consumption_verified=False),'INPUT_SUBMISSION_SAMPLE_MISMATCH'),
    (dict(reason='ORIGINAL_HELPER_CONTINUES'),'LEGACY_CONTINUE_WITHOUT_PLAN_PROOF')])
def test_old_fallback_or_unverified_labels_cannot_reenter_bc(tmp_path,extra,reason):
    env=DummyVecEnv([Env]);model=PPO('MlpPolicy',env,n_steps=4,batch_size=4,device='cpu',seed=4)
    bc=ActorBC(model,.1,.001);observer=SelfplayStudentObserver(model,bc,out=tmp_path)
    x=np.zeros(3,np.float32);before=parameter_hash(model.policy)
    try:
        observer.begin_episode();context=dict(frame=0,seat=0,character=1)
        observer.predict(context,x)
        source=dict(context,valid=True,action=10,available_frame=4,**extra)
        observer(source,x);observer.finish_episode()
        assert source['valid'] and bc.updates==0 and parameter_hash(model.policy)==before
        assert observer.counts['masked_source:'+reason]==1 and observer.valid_labels==0
    finally:env.close()


def test_cli_cannot_reenter_legacy_input_label_collection(monkeypatch):
    import train_cross_teaching
    monkeypatch.setattr('sys.argv',['train','--config','not-read.yaml','--observation','not-read.yaml',
        '--output','not-created','--mode','alternating','--teacher-observer','--live-teacher-frames','7200',
        '--cycles','1','--decisions-per-cycle','256','--seed','1'])
    with pytest.raises(ValueError,match='strict source labels'):train_cross_teaching.main()
