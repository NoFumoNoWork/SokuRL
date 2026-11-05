import copy,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.logger import configure
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from test_recurrent_action63 import obs
from test_position_residual_ppo import Observations
from soku_rl.rl.position_reference_ppo import (initialize_combined,PositionCombinedPPO,
    FixedPositionReference,PositionActorBC,FIXED_FACTOR)
from soku_rl.rl.position_residual_ppo import initialize_from_bc
from soku_rl.rl.ppo_reference import ReferenceConfig,PROTECTED
from soku_rl.rl.combat_branch_bc import GROUPS
from soku_rl.rl.settlement_labels import sha256
from soku_rl.rl.source_training import tree_equal
from soku_rl.rl.ppo import parameter_hash
from soku_rl.policy.action63 import INDEX
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'rl/runs/position-actor-residual-bc-20261102/train/epoch-2-game-569.pt'

def inputs():
    h=np.r_[np.arange(20,dtype=np.float32)/100,np.ones(5,np.float32)]
    return np.stack([np.r_[obs(),h]]*8).astype(np.float32)

def model():
    torch.set_num_threads(1)
    env=DummyVecEnv([lambda:Observations(inputs()),lambda:Observations(inputs())])
    return initialize_combined(SOURCE,env,dict(learning_rate=3e-5,n_steps=4,batch_size=4,n_epochs=1,gamma=1.,gae_lambda=.99,ent_coef=.01),17)[0]

def fill(m,keep):
    m._current_progress_remaining=1.;m.set_logger(configure(None,[]));b=m.rollout_buffer
    z=lambda:tuple(torch.zeros(1,2,256) for _ in range(2));state=RNNStates(z(),z())
    for i in range(4):
        x=np.stack([inputs()[i]]*2);s=np.full(2,i==0,np.float32)
        with torch.no_grad():a,v,lp,next_state=m.policy(torch.tensor(x),state,torch.tensor(s),True)
        b.pending_durations=np.array([4,4]);b.add(x,a.numpy().reshape(2,1),np.array([.1,-.2]),s,v,lp,lstm_states=state);state=next_state
    b.compute_returns_and_advantage(torch.zeros(2),np.zeros(2,bool))
    if hasattr(b,'actor_keep'):b.actor_keep[:]=keep;b.credit_ready=True

def test_combined_initial_identity_and_all_keep_equals_plain_ppo():
    combined=model();plain,actor,_=initialize_from_bc(SOURCE,combined.env,
        dict(learning_rate=3e-5,n_steps=4,batch_size=4,n_epochs=1,gamma=1.,gae_lambda=.99,ent_coef=.01),17)
    assert parameter_hash(combined.policy)==parameter_hash(plain.policy)
    x=torch.tensor(inputs());s=torch.zeros(len(x));s[0]=1;z=lambda:tuple(torch.zeros(1,1,256) for _ in range(2))
    actor.set_training_mode(False);combined.policy.set_training_mode(False)
    with torch.no_grad():
        a=actor.get_distribution(x,z(),s)[0].distribution.probs.clone()
        b=combined.policy.get_distribution(x,z(),s)[0].distribution.probs
        assert torch.equal(a,b)
    fill(combined,1);fill(plain,1);np.random.seed(3);combined.train();np.random.seed(3);plain.train()
    for k,v in combined.policy.state_dict().items():torch.testing.assert_close(v,plain.policy.state_dict()[k],atol=1e-7,rtol=1e-6)

def test_all_filtered_keeps_actor_and_history_but_updates_critic():
    m=model();fill(m,0);before=copy.deepcopy(m.policy.state_dict());m.train()
    for k,v in before.items():
        if k.startswith(('action_net.','state_branch.','lstm_actor.','mlp_extractor.policy_net.','history_encoder.')):
            assert torch.equal(v,m.policy.state_dict()[k]),k
    assert not torch.equal(before['value_net.weight'],m.policy.value_net.weight)
    assert np.array_equal(m.rollout_buffer.durations,np.full((4,2),4))

def fixture(tmp_path,m):
    bank=tmp_path/'bank';bank.mkdir();acts=[INDEX['5A'],INDEX['6A'],INDEX['2A']]
    np.savez(bank/'train.npz',keys=np.zeros((6,532),np.float32),gates=np.zeros((6,8),np.int32),
        targets=np.eye(63,dtype=bool)[acts*2],frame=np.array([0,12,24]*2),seat=np.zeros(6,np.int8),
        group=np.array(list(GROUPS)*2),chain=np.array(['c0','c1','c2']*2),game=np.repeat([0,1],3))
    (bank/'report.json').write_text(json.dumps(dict(status='PASS_OFFLINE_RETRIEVAL_MEASUREMENT',sealed_test_used=False,
        checkpoint_sha256=PROTECTED,selected=dict(train=['g0','g1']),radius=1)))
    def episodes(game):
        valid=np.zeros(8,bool);valid[[0,3,6]]=True;targets=np.zeros((8,63),bool);targets[[0,3,6],acts]=True
        actions=np.zeros(8,np.int64);actions[[0,3,6]]=acts
        yield dict(game_id=game,phase=0,seat=0,obs=inputs(),actions=actions,valid=valid,acceptable_actions=targets,
            branch_masks={g:np.arange(8)==i for g,i in zip(GROUPS,[0,3,6])})
    data=SimpleNamespace(train=['g0','g1'],episodes=episodes,reference_identity={'fixture':1})
    cfg=ReferenceConfig(str(bank),sha256(bank/'train.npz'),window=4,max_labels=2,max_source_updates=2)
    return data,cfg,FixedPositionReference(m,data,cfg)

def test_fixed_reference_1506_updates_history_preserves_adam_critic_and_joint_restore(tmp_path):
    m=model();data,cfg,ref=fixture(tmp_path,m)
    assert all(ref.factor(t)==FIXED_FACTOR for t in (0,100,10**12))
    before=copy.deepcopy(m.policy.state_dict());adam=copy.deepcopy(m.policy.optimizer.state_dict())
    for i in range(3):
        prepared=ref.prepare_cycle(i);result=ref.update(i+1)
        assert result['factor']==FIXED_FACTOR and 1<=result['updates']<=3
        assert result['labels']<=2 and result['critic_prediction_change']['labels']>0
    assert any(not torch.equal(v,m.policy.state_dict()[k]) for k,v in before.items() if k.startswith('history_encoder.'))
    assert tree_equal(adam,m.policy.optimizer.state_dict())
    for k,v in before.items():
        if k.startswith(('value_net.','lstm_critic.','mlp_extractor.value_net.')):assert torch.equal(v,m.policy.state_dict()[k])
    m.save(tmp_path/'final.zip');ref.save(tmp_path,'final');restored=PositionCombinedPPO.load(tmp_path/'final.zip',device='cpu')
    ref2=FixedPositionReference(restored,data,cfg);ref2.restore(tmp_path)
    assert tree_equal(m.policy.optimizer.state_dict(),restored.policy.optimizer.state_dict())
    assert tree_equal(ref.bc.optimizer.state_dict(),ref2.bc.optimizer.state_dict())
    a=ref.prepare_cycle(4);b=ref2.prepare_cycle(4)
    assert {k:v for k,v in a.items() if k!='seconds'}=={k:v for k,v in b.items() if k!='seconds'}
    ref.update(5);ref2.update(5);assert parameter_hash(m.policy)==parameter_hash(restored.policy)
    with pytest.raises(ValueError):
        PositionActorBC(m).step(inputs()[:1,:1481],np.zeros(1,np.int64),np.ones(1,bool),np.ones(1,np.float32))
