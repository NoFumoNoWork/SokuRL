"""Recurrent policy, duration PPO and causal BC synthetic correctness tests."""
import copy
import numpy as np
import pytest
import torch
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3.common.vec_env import DummyVecEnv
from sb3_contrib.common.recurrent.type_aliases import RNNStates

from soku_rl.rl.recurrent_action63 import (
    RecurrentAction63Policy,Action63RecurrentPPO,SequenceActorBC,recurrent_policy_kwargs,causal_actor_distribution)
from soku_rl.rl.frame_decisions import NativeDurationCallback,duration_advantages
from soku_rl.rl.action63 import CHARACTER_INDEX,CONTROL_INDEX
from soku_rl.policy.action63 import INDEX


def obs(character=1):
    value=np.zeros(1481,np.float32);value[CHARACTER_INDEX]=character
    return value


def policy():
    torch.set_num_threads(1);torch.manual_seed(17)
    return RecurrentAction63Policy(spaces.Box(-np.inf,np.inf,(1481,),np.float32),
        spaces.Discrete(63),lambda _:3e-5,**recurrent_policy_kwargs())


def states(n=1):
    pi=tuple(torch.zeros(1,n,256) for _ in range(2))
    vf=tuple(torch.zeros(1,n,256) for _ in range(2))
    return RNNStates(pi,vf)


def test_sequence_matches_repeated_single_steps_and_masks():
    p=policy();x=torch.tensor(np.stack([obs(),obs(),obs()]))
    x[1,8]=100;x[2,8]=500
    starts=torch.tensor([1.,0.,0.]);initial=states()
    batched,_=p.get_distribution(x,initial.pi,starts)
    batched_probs=batched.distribution.probs.detach().clone()
    memory=initial.pi;probs=[]
    for i in range(3):
        d,memory=p.get_distribution(x[i:i+1],memory,starts[i:i+1]);probs.append(d.distribution.probs)
    torch.testing.assert_close(batched_probs,torch.cat(probs),atol=1e-6,rtol=1e-5)
    busy=torch.tensor(obs())[None];busy[0,CONTROL_INDEX]=(INDEX['623B']+1)/63
    d,_=p.get_distribution(busy,initial.pi,torch.ones(1))
    assert d.distribution.probs[0,INDEX['5move']]==1
    masked,_=p.get_distribution(torch.tensor(obs(0))[None],initial.pi,torch.ones(1))
    assert masked.distribution.probs[0,INDEX['6C']]==0


def test_reset_and_lane_isolation_forward_evaluate():
    p=policy();x=torch.tensor(np.stack([obs(),obs()]));initial=states(2)
    initial.pi[0][:,0]=5;initial.pi[1][:,0]=3
    starts=torch.tensor([1.,0.])
    action,value,logp,next_states=p(x,initial,starts)
    vv,ll,_=p.evaluate_actions(x,action,initial,starts)
    torch.testing.assert_close(value,vv);torch.testing.assert_close(logp,ll)
    _,_,_,zero=p(x,states(2),torch.zeros(2))
    torch.testing.assert_close(next_states.pi[0],zero.pi[0])
    assert next_states.pi[0].shape==(1,2,256)
    changed=states(2);changed.pi[0][:,0]=5
    _,_,_,different=p(x,changed,torch.zeros(2))
    assert not torch.equal(different.pi[0][:,0],zero.pi[0][:,0])
    torch.testing.assert_close(different.pi[0][:,1],zero.pi[0][:,1])


def test_causal_future_and_burn_in_state_equivalence():
    p=policy();x=torch.tensor(np.stack([obs()]*12));x[:,8]=torch.arange(12)*50
    starts=torch.zeros(12);starts[0]=1
    d,_=p.get_distribution(x,states().pi,starts);original=d.distribution.probs.detach().clone()
    changed=x.clone();changed[8:,8]+=500
    d,_=p.get_distribution(changed,states().pi,starts)
    torch.testing.assert_close(original[:8],d.distribution.probs[:8],atol=1e-6,rtol=1e-5)
    with torch.no_grad():_,prefix_state=p.get_distribution(x[:8],states().pi,starts[:8])
    d,_=p.get_distribution(x[8:],prefix_state,starts[8:])
    torch.testing.assert_close(original[8:],d.distribution.probs,atol=1e-6,rtol=1e-5)


class TinyEnv(gym.Env):
    observation_space=spaces.Box(-np.inf,np.inf,(1481,),np.float32)
    action_space=spaces.Discrete(63)
    def reset(self,seed=None,options=None):
        super().reset(seed=seed);self.n=0
        return obs(),{}
    def step(self,action):
        self.n+=1;x=obs();x[8]=self.n*10
        return x,float(action==INDEX['5A']),self.n%5==0,False,dict(decision_native_frames=2 if self.n%5==0 else 4)


def model():
    torch.set_num_threads(1)
    return Action63RecurrentPPO(RecurrentAction63Policy,DummyVecEnv([TinyEnv,TinyEnv]),
        n_steps=8,batch_size=8,n_epochs=1,gamma=1,gae_lambda=.99,seed=17,
        policy_kwargs=recurrent_policy_kwargs(),device='cpu')


def test_actual_recurrent_ppo_update_duration_and_save_restore(tmp_path):
    m=model();before=copy.deepcopy(m.policy.state_dict())
    m.learn(16,callback=NativeDurationCallback())
    assert m._n_updates==1
    assert not torch.equal(before['lstm_actor.weight_ih_l0'],m.policy.lstm_actor.weight_ih_l0)
    assert not torch.equal(before['lstm_critic.weight_ih_l0'],m.policy.lstm_critic.weight_ih_l0)
    assert set(m.rollout_buffer.durations.flatten())=={2,4}
    m.save(tmp_path/'model')
    loaded=Action63RecurrentPPO.load(tmp_path/'model.zip',device='cpu')
    for name,tensor in m.policy.state_dict().items():torch.testing.assert_close(tensor,loaded.policy.state_dict()[name],atol=0,rtol=0)
    x=np.stack([obs(),obs()]);a,h=m.predict(x,episode_start=np.ones(2,bool),deterministic=True)
    aa,hh=loaded.predict(x,episode_start=np.ones(2,bool),deterministic=True)
    assert np.array_equal(a,aa)
    for v,w in zip(h,hh):np.testing.assert_array_equal(v,w)
    loaded.set_env(DummyVecEnv([TinyEnv,TinyEnv]));loaded.learn(16,callback=NativeDurationCallback())


def test_bc_updates_actor_lstm_not_critic_and_keeps_masked_time():
    m=model();bc=SequenceActorBC(m,coefficient=1,learning_rate=.01)
    x=np.stack([obs() for _ in range(8)]);x[:,8]=np.arange(8)*100
    actions=np.full(8,INDEX['5A'],np.int64);actions[2]=-1
    valid=np.ones(8,bool);valid[2]=False
    starts=np.zeros(8);starts[0]=1
    before=copy.deepcopy(m.policy.state_dict())
    result=bc.step(x,actions,valid,starts)
    assert result['updated'] and result['valid']==7
    assert not torch.equal(before['lstm_actor.weight_ih_l0'],m.policy.lstm_actor.weight_ih_l0)
    for k,v in before.items():
        if k.startswith(('lstm_critic.','value_net.','mlp_extractor.value_net.')):
            assert torch.equal(v,m.policy.state_dict()[k])
    with pytest.raises(ValueError,match='prefix required'):
        bc.step(x,actions,valid,np.zeros(8))
    bc.step(x[4:],actions[4:],valid[4:],np.zeros(4),prefix=x[:4],prefix_starts=starts[:4])
    assert bc.updates==2
    bad=np.full(8,INDEX['6C'],np.int64)
    with pytest.raises(ValueError,match='legal'):
        bc.step(np.stack([obs(0)]*8),bad,np.ones(8,bool),starts)


def test_duration_callback_required():
    m=model()
    with pytest.raises(RuntimeError,match='duration callback'):
        m.learn(16)


def test_bc_equivalent_charge_targets_and_critic_isolation():
    m=model();bc=SequenceActorBC(m,coefficient=1,learning_rate=.01)
    x=np.stack([obs()]*4);starts=np.array([1,0,0,0],np.float32)
    targets=np.zeros((4,63),bool)
    choices=[INDEX['hold2B_24'],INDEX['hold2B_48']]
    targets[[0,2,3],:]=False
    targets[0,choices]=targets[2,choices]=targets[3,choices]=True
    valid=targets.any(1);actions=np.full(4,-1,np.int64)
    with torch.no_grad():
        d,_=m.policy.get_distribution(torch.tensor(x),states().pi,torch.tensor(starts))
        expected=float(-torch.logsumexp(d.distribution.logits[torch.tensor(valid)][:,choices],1).mean())
    before=copy.deepcopy(m.policy.state_dict())
    result=bc.step(x,actions,valid,starts,acceptable_actions=targets)
    assert result['nll']==pytest.approx(expected,rel=1e-6)
    assert result['updated'] and result['valid']==3
    assert not torch.equal(before['action_net.weight'],m.policy.action_net.weight)
    for k,v in before.items():
        if k.startswith(('lstm_critic.','value_net.','mlp_extractor.value_net.')):
            assert torch.equal(v,m.policy.state_dict()[k])
    bad=targets.copy();bad[1,choices]=True
    with pytest.raises(ValueError,match='hidden targets'):
        bc.step(x,actions,valid,starts,acceptable_actions=bad)
    bad=targets.copy();bad[0]=False
    with pytest.raises(ValueError,match='Empty'):
        bc.step(x,actions,valid,starts,acceptable_actions=bad)
    with pytest.raises(ValueError,match='boolean'):
        bc.step(x,actions,valid,starts,acceptable_actions=targets.astype(np.float32))


def test_bc_singleton_set_is_identical_to_scalar_update():
    a=model();b=model()
    bc1=SequenceActorBC(a,coefficient=1,learning_rate=.01)
    bc2=SequenceActorBC(b,coefficient=1,learning_rate=.01)
    x=np.stack([obs()]*4);actions=np.full(4,INDEX['5A'],np.int64)
    valid=np.ones(4,bool);starts=np.array([1,0,0,0],np.float32)
    targets=np.zeros((4,63),bool);targets[:,INDEX['5A']]=True
    r1=bc1.step(x,actions,valid,starts)
    r2=bc2.step(x,actions,valid,starts,acceptable_actions=targets)
    assert r1['nll']==r2['nll']
    for k,v in a.policy.state_dict().items():
        torch.testing.assert_close(v,b.policy.state_dict()[k],atol=0,rtol=0)


@pytest.mark.parametrize('internal_reset',[False,True])
def test_bc_fused_first_reset_preserves_outputs_memory_and_gradients(internal_reset):
    p=policy();x=torch.tensor(np.stack([obs()]*12));x[:,8]=torch.arange(12)*50
    starts=torch.zeros(12);starts[0]=1
    if internal_reset:starts[6]=1
    initial=tuple(torch.full((1,1,256),3.) for _ in range(2))
    reference,memory=p.get_distribution(x,initial,starts)
    loss=-reference.distribution.logits[:,INDEX['5A']].mean();loss.backward()
    gradients={k:v.grad.clone() for k,v in p.named_parameters() if v.grad is not None}
    p.zero_grad(set_to_none=True)
    actual,next_memory=causal_actor_distribution(p,x,initial,starts)
    (-actual.distribution.logits[:,INDEX['5A']].mean()).backward()
    torch.testing.assert_close(reference.distribution.probs,actual.distribution.probs,atol=2e-6,rtol=2e-5)
    for a,b in zip(memory,next_memory):torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
    for k,v in p.named_parameters():
        if k in gradients:torch.testing.assert_close(gradients[k],v.grad,atol=2e-6,rtol=2e-4)
    assert starts[0]==1
