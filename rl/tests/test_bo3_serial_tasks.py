"""Exact serial BO3 quotas, live optimizer preservation and additive rewards."""
from collections import Counter
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from train_bo3_cards import budget, phase_plan, rebind_rollout, initialize_lfo_state
from soku_rl.rl.bo3_training_env import BO3FrameAccounting
from test_bo3_training_env import facts


@pytest.mark.parametrize('target,size', [(100,25),(800,200)])
def test_exact_serial_homogeneous_balanced_phases(target,size):
    plans = phase_plan(target,serial=True)
    assert len(plans)==4 and [p['target'] for p in plans]==[size]*4
    assert [p['role'] for p in plans]==['MarisaGod','MarisaPassive']*2
    pairs, slots = Counter(), Counter()
    for plan in plans:
        assert sum(plan['quotas'])==size
        assert len(set(role for role,seat in plan['lanes']))==1
        assert Counter(seat for role,seat in plan['lanes'])=={0:2,1:2}
        for slot, ((role,seat), quota) in enumerate(zip(plan['lanes'],plan['quotas'])):
            pairs[role,seat]+=quota;slots[slot]+=quota
    assert set(pairs.values())=={target//4} and set(slots.values())=={target//4}
    if target==100:
        assert [p['quotas'].index(7) for p in plans]==[0,2,1,3]


def test_serial_pilot_two_full_four_lane_phases_and_old_fixture_unchanged():
    assert budget(SimpleNamespace(mode='pilot'))==(8,320)
    assert budget(SimpleNamespace(mode='pilot',serial_tasks=True))==(16,320)
    plans=phase_plan(16,serial=True,pilot=True)
    assert [p['role'] for p in plans]==['MarisaGod','MarisaPassive']
    assert all(p['quotas']==[2]*4 for p in plans)
    legacy=phase_plan(8,serial=False,pilot=True)
    assert len(legacy)==1 and legacy[0]['quotas']==[2]*4
    assert len(set(role for role,seat in legacy[0]['lanes']))==2
    assert budget(SimpleNamespace(mode='train',max_round=800,ppo_only_control=True))==(800,7200)


def test_lfo_continuation_preserves_identity_counter_and_other_metadata():
    model=SimpleNamespace(bo3_lfo_state=dict(manifest_sha256='a',updates=31,receipt='kept'))
    assert initialize_lfo_state(model,'a')==31
    assert model.bo3_lfo_state['receipt']=='kept'
    with pytest.raises(ValueError,match='identity'):
        initialize_lfo_state(model,'b')
    assert model.bo3_lfo_state['updates']==31


def test_actual_card_model_adam_and_policy_survive_resize_and_new_phase():
    from soku_rl.rl.factual65_policy import CardFactualPPO,CardFactualPolicy
    from soku_rl.rl.combat_branch_bc import ActualRecurrentHistory
    from audit_bo3_lfo_update import state_sha
    class Env(gym.Env):
        observation_space=gym.spaces.Box(-np.inf,np.inf,(1547,),np.float32)
        action_space=gym.spaces.Discrete(65)
        def reset(self,*,seed=None,options=None):return np.zeros(1547,np.float32),{}
        def step(self,action):raise AssertionError('No games or PPO training in this test')
    previous_threads=torch.get_num_threads();torch.set_num_threads(1)
    try:
        with torch.random.fork_rng():
            env=DummyVecEnv([Env]*4)
            model=CardFactualPPO(CardFactualPolicy,env,n_steps=256,batch_size=256,n_epochs=4,gamma=1.,device='cpu')
            parameter=model.policy.action_net.bias
            parameter.grad=torch.ones_like(parameter)
            model.policy.optimizer.step();model.policy.optimizer.zero_grad()
            model.num_timesteps=12345;model._n_updates=80
            model.bo3_lfo_state=dict(updates=9,manifest_sha256='same')
            policy,adam=model.policy,model.policy.optimizer
            digest=state_sha(adam.state_dict())
            history=ActualRecurrentHistory();history.histories=[[]]
            smaller=DummyVecEnv([Env])
            kept=(np.zeros((1,1547),np.float32),np.ones(1,bool))
            first=rebind_rollout(model,smaller,history,retained=kept)
            assert first['same_optimizer_object'] and model.policy is policy
            assert model.rollout_buffer.n_envs==1 and model._last_lstm_states.pi[0].shape==(1,1,256)
            second=rebind_rollout(model,env,history)
            assert second['fresh_matches'] and model.policy.optimizer is adam
            assert state_sha(adam.state_dict())==digest
            assert model._last_obs is None and model._last_lstm_states.pi[0].shape==(1,4,256)
            assert model.num_timesteps==12345 and model._n_updates==80
            assert model.bo3_lfo_state['updates']==9
            assert model.rollout_buffer.buffer_size==256 and model.rollout_buffer.n_envs==4
    finally:torch.set_num_threads(previous_threads)


def test_round_rewards_include_terminal_payoff_exclude_refill_and_forfeit():
    book=BO3FrameAccounting(0,10)
    book.observe(*facts())
    book.observe(*facts(5,hp=(9000,8000)))
    book.observe(*facts(10,hp=(9000,8000)))
    book.observe(*facts(10,hp=(0,8000)),synthetic=True)
    book.observe(*facts(11,hp=(0,8000),scores=(0,1),round=1))
    book.observe(*facts(20,scores=(0,1),round=1))
    book.observe(*facts(30,scores=(0,1),round=1))
    book.observe(*facts(30,hp=(0,10000),scores=(0,1),round=1),synthetic=True)
    book.observe(*facts(31,hp=(0,10000),scores=(0,2),round=2,final=True))
    rounds=book.adapter.accounting.rounds
    assert [r['reward'] for r in rounds]==pytest.approx([-.9,-2.])
    assert [r['signed_net_hp'] for r in rounds]==[1000.,0.]
    assert sum(r['reward'] for r in rounds)==pytest.approx(book.total)
    assert rounds[-1]['match_terminal_reward']==-1.
