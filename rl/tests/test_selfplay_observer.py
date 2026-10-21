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
