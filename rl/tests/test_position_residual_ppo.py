import json
from pathlib import Path
from types import SimpleNamespace
import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3.common.vec_env import DummyVecEnv
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from soku_rl.rl.position_residual_ppo import (PositionRing,PositionHistoryView,
    initialize_from_bc,PositionResidualPPO)
from soku_rl.rl.position_history import encode_history
from soku_rl.rl.position_actor_residual_bc import attach_past_history
from soku_rl.rl.danger_contract import FIGHTER_WIDTH
from soku_rl.rl.frame_decisions import NativeDurationCallback
from soku_rl.rl.recurrent_action63 import causal_actor_distribution
from soku_rl.rl.source_training import tree_equal

ROOT=Path(__file__).resolve().parents[2]

def test_exact_frame_history_matches_offline_and_rejects_gaps():
    ring=PositionRing();p=np.arange(101*4,dtype=np.float32).reshape(101,4)
    for i,row in enumerate(p):
        ring.add(100+i,row)
        full=encode_history(p,np.array([i]))[0]
        np.testing.assert_array_equal(ring.vector(),np.r_[full[4:24],full[25:]])
    with pytest.raises(ValueError):ring.add(202,p[-1])
    with pytest.raises(ValueError):ring.add(200,p[-1]+1)
    ring.clear();ring.add(0,p[0]);assert not ring.vector().any()

class Observations(gym.Env):
    def __init__(self,obs):
        self.obs=obs;self.observation_space=gym.spaces.Box(-np.inf,np.inf,obs.shape[1:],np.float32)
        self.action_space=gym.spaces.Discrete(63);self.at=0
    def reset(self,seed=None,options=None):self.at=0;return self.obs[0].copy(),{}
    def step(self,action):
        self.at+=1
        return self.obs[self.at%len(self.obs)].copy(),float(action%3)/10,self.at>=12,False,dict(decision_native_frames=4)

def test_terminal_history_and_autoreset_isolation(monkeypatch):
    import soku_rl.rl.position_residual_ppo as mod
    width=8+2*FIGHTER_WIDTH
    row=np.zeros((1,1481),np.float32)
    base=DummyVecEnv([lambda:Observations(row)]);base.frame_observer=None
    view=PositionHistoryView(base);view.reset()
    monkeypatch.setattr(mod,'decode_shared',lambda value,schema:value)
    def frame(i,done=False):
        point=SimpleNamespace(world=dict(frame=i),players=[dict(x=i,y=2*i),dict(x=3*i,y=4*i)])
        view._frame(0,None,point,done,{})
    for i in range(1,9):frame(i,i==8)
    terminal=row[0].copy();terminal[width]=8;terminal[[8,9,8+FIGHTER_WIDTH,9+FIGHTER_WIDTH]]=[8,16,24,32]
    infos=[dict(terminal_observation=terminal)]
    result=view._append(row,np.array([True]),infos)
    assert infos[0]['terminal_observation'].shape==(1506,)
    np.testing.assert_array_equal(infos[0]['terminal_observation'][1481:1485],np.array([2,4,6,8],np.float32)/1280)
    assert not result[0,1481:].any()
    for i in range(1,7):frame(i)
    current=terminal.copy();current[width]=6;current[[8,9,8+FIGHTER_WIDTH,9+FIGHTER_WIDTH]]=[6,12,18,24]
    extra=view._append(current[None])[0,1481:]
    assert extra[20]==1 and not extra[21:].any()
    np.testing.assert_array_equal(extra[:4],0)
    view.close()

def test_bc_distribution_critic_gradients_and_optimizer_restore(tmp_path):
    from train_hit_guard import Data
    from stable_baselines3.common.logger import configure
    torch.set_num_threads(1)
    run=ROOT/'rl/runs/position-actor-residual-bc-20261102/train'
    checkpoint=run/json.loads((run/'report.json').read_text())['best_checkpoint']
    data=Data();game=data.validation[0]
    prep=ROOT/'rl/runs/position-history-bc-prep-20261102/data'
    case=next(v for v in json.loads((prep/'report.json').read_text())['games'] if v['game_id']==game)
    ep=attach_past_history(next(data.episodes(game)),np.load(prep/case['sidecar'])['positions'],FIGHTER_WIDTH)
    obs=ep['obs'][:128];env=DummyVecEnv([lambda:Observations(obs)])
    settings=dict(learning_rate=3e-5,n_steps=8,batch_size=8,n_epochs=1,gamma=1.,gae_lambda=.99,ent_coef=.01)
    model,actor,_=initialize_from_bc(checkpoint,env,settings,20261103)
    model.policy.set_training_mode(False);actor.set_training_mode(False)
    x=torch.tensor(obs);starts=torch.zeros(len(x));starts[0]=1
    zero=lambda:tuple(torch.zeros(1,1,256) for _ in range(2))
    with torch.no_grad():
        a,sa=causal_actor_distribution(actor,x,zero(),starts)
        b,sb=causal_actor_distribution(model.policy,x,zero(),starts)
        assert torch.equal(a.distribution.probs,b.distribution.probs)
        assert all(torch.equal(i,j) for i,j in zip(sa,sb))
        old=actor.base.predict_values(x[:,:1481],zero(),starts)
        new=model.policy.predict_values(x,zero(),starts)
        assert torch.equal(old,new)
        alt=x.clone();alt[:,1481:]=0
        assert torch.equal(new,model.policy.predict_values(alt,zero(),starts))
        state=RNNStates(zero(),zero());act,val,lp,_=model.policy(x,state,starts,True)
        val2,lp2,_=model.policy.evaluate_actions(x,act,state,starts)
        assert torch.equal(val,val2) and torch.equal(lp,lp2)
    before={k:v.clone() for k,v in model.policy.state_dict().items()}
    model.set_logger(configure(str(tmp_path/'logs'),['csv']))
    model.learn(16,callback=NativeDurationCallback())
    assert model.policy.optimizer.state
    for prefix in ('history_encoder.','action_net.','value_net.'):
        assert any(not torch.equal(v,model.policy.state_dict()[k]) for k,v in before.items() if k.startswith(prefix))
    model.save(tmp_path/'model.zip');restored=PositionResidualPPO.load(tmp_path/'model.zip',device='cpu')
    assert tree_equal(model.policy.optimizer.state_dict(),restored.policy.optimizer.state_dict())
    assert all(torch.equal(v,restored.policy.state_dict()[k]) for k,v in model.policy.state_dict().items())
    assert restored.position_history_contract==model.position_history_contract
    env.close()
