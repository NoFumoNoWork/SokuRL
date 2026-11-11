"""CPU forward/compiler/optimizer contracts; no games or PPO training."""
from copy import deepcopy

import gymnasium as gym
import numpy as np
import pytest
import torch
from gymnasium import spaces
from sb3_contrib.common.recurrent.type_aliases import RNNStates

from soku_rl.policy import action63, action65
from soku_rl.rl.factual65_policy import (
    CardFactualPolicy, CardFactualPPO, Action65Controller, Action65View,
    ENEMY_ID, HISTORY_ENEMY_IDS, segment_enemy_id_mask, policy_kwargs,
)
from soku_rl.rl.danger_contract import ACTION63_CONTROL_INDEX as CONTROL, ACTION63_CHARACTER_INDEX as CHAR
from soku_rl.rl.source_training import tree_equal
from test_command_panel import compiler
from test_grounded_ppo import observations


def policy():
    torch.set_num_threads(1)
    return CardFactualPolicy(spaces.Box(-np.inf,np.inf,(1547,),np.float32),spaces.Discrete(65),lambda _:3e-5)


def recurrent_state(lanes=1):
    z=lambda:tuple(torch.zeros(1,lanes,256) for _ in range(2))
    return RNNStates(z(),z())


def test_episode_state_replay_matches_rollout_after_update_and_lane_reset():
    from types import SimpleNamespace
    from soku_rl.rl.combat_branch_bc import ActualRecurrentHistory

    actor_critic = policy()
    rows = observations(12)
    model = SimpleNamespace(policy=actor_critic, device=torch.device('cpu'))
    legacy = ActualRecurrentHistory()
    replay = ActualRecurrentHistory(replay_episode_state=CardFactualPolicy.replay_episode_state)
    replay.histories = legacy.histories = [list(rows[:7]), [], list(rows[8:])]

    with torch.no_grad():
        actor_critic.lstm_actor.weight_ih_l0.add_(0.01)
        actor_critic.lstm_critic.weight_ih_l0.sub_(0.01)
        rng = torch.get_rng_state().clone()
        legacy.refresh(model)
        expected = model._last_lstm_states
        replay.refresh(model)
        for expected_pair, actual_pair in zip(expected, model._last_lstm_states):
            for expected_tensor, actual_tensor in zip(expected_pair, actual_pair):
                torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)
                assert actual_tensor[:, 1].count_nonzero() == 0
        assert torch.equal(rng, torch.get_rng_state())


def test_all_original63_programs_exact_and_two_card_key_pulses():
    from sokurl_platform.command_input import CommandPlayer
    source=compiler();old=action63.Action63Compiler(source);new=action65.Action65Compiler(source)
    assert action65.ACTIONS[:63]==action63.ACTIONS
    for name in action63.ACTIONS:assert new.program(name)==old.program(name)
    for name,column in [('change_card',6),('use_card',7)]:
        player=CommandPlayer(new.program(name))
        press=player.next(0,1,segment=1);release=player.next(1,1,segment=1)
        assert press[column]==1 and sum(abs(v) for v in press)==1
        assert release==(0,)*8 and player.done
    assert action65.contract()['control_denominator']==65


def test_controller65_context_and_card_protection():
    from test_delayed_intents import state
    controller=Action65Controller(compiler())
    current=dict(state(),character=1)
    controller.select(64,current)
    assert controller.context()[0]==1 and controller.attack_busy
    assert not controller.allows(63,1) and controller.allows(action65.INDEX['5move'],1)
    controller.select(action65.INDEX['5move'],current)
    assert controller.active==64  # Forced continuation does not replace card pulse.


def test_mask_normalization_card_busy_and_old63_code_rejection():
    p=policy();x=torch.from_numpy(observations(4));x[:,CHAR]=torch.tensor([0,1,1,1])
    x[2,CONTROL]=65/65;x[3,CONTROL]=(action65.INDEX['6D']+1)/65
    mask=p.action_masks(x)
    assert mask.sum(1).tolist()==[52,60,1,60]
    assert mask[2,action65.INDEX['5move']] and mask[:2,63:].all()
    bad=x.clone();bad[0,CONTROL]=1/63
    with pytest.raises(ValueError,match='65 normalization'):p.action_masks(bad)


def test_residual_inputs_ignore_enemy_exact_id_but_main_features_keep_it():
    p=policy();x=torch.from_numpy(observations(2));changed=x.clone()
    changed[:,ENEMY_ID]=602;changed[:,HISTORY_ENEMY_IDS[0]]=602
    assert torch.equal(p.state_branch.inputs(x),p.state_branch.inputs(changed))
    # Nonzero last layer makes this an actual history dependence test.
    torch.nn.init.normal_(p.history_encoder.network[-1].weight,std=.02)
    assert torch.equal(p.history_encoder(x[:,1481:]),p.history_encoder(changed[:,1481:]))
    assert not torch.equal(p.extract_features(x),p.extract_features(changed))
    own=x.clone();own[:,1483]=500
    assert not torch.equal(p.history_encoder(x[:,1481:]),p.history_encoder(own[:,1481:]))


def test_explicit_missing_token_and_segment_mask_chunk_consistency():
    x=observations(6);segments=np.array([101,101,101,202,202,202])
    masked=segment_enemy_id_mask(x,segments,{101})
    chunks=np.concatenate([segment_enemy_id_mask(x[:2],segments[:2],{101}),
                           segment_enemy_id_mask(x[2:],segments[2:],{101})])
    np.testing.assert_array_equal(masked,chunks)
    assert (masked[:3,ENEMY_ID]==-1).all() and (masked[:3,HISTORY_ENEMY_IDS[0]]==-1).all()
    assert (masked[:3,HISTORY_ENEMY_IDS[1:]]==0).all()
    np.testing.assert_array_equal(masked[3:],x[3:])
    p=policy();a=torch.from_numpy(x);b=torch.from_numpy(masked)
    # Missing and genuine action0 have different feature representations.
    assert not torch.equal(p.extract_features(a[:3]),p.extract_features(b[:3]))
    assert torch.equal(p.state_branch.inputs(a),p.state_branch.inputs(b))


def test_forward_logprob_backward_and_policy_save_load(tmp_path):
    p=policy();p.set_training_mode(False)
    x=torch.from_numpy(segment_enemy_id_mask(observations(4),np.array([1,1,2,2]),{1}))
    starts=torch.tensor([1.,0,1,0]);states=recurrent_state()
    actions,values,logp,following=p(x,states,starts,deterministic=True)
    values2,logp2,entropy=p.evaluate_actions(x,actions,states,starts)
    torch.testing.assert_close(values,values2);torch.testing.assert_close(logp,logp2)
    assert following.pi[0].shape==(1,1,256)
    p.optimizer.zero_grad()
    # Explicit card label proves the new columns receive gradients.
    _,card_logp,_=p.evaluate_actions(x,torch.tensor([63,64,63,64]),states,starts)
    loss=-card_logp.mean()+values.square().mean()-.01*entropy.mean()
    loss.backward()
    assert p.action_net.weight.grad[63:].abs().sum()>0
    assert p.features_extractor.missing_enemy_id.grad.abs().sum()>0
    assert all(torch.isfinite(v.grad).all() for v in p.parameters() if v.grad is not None)
    p.optimizer.step();p.save(tmp_path/'policy.pt')
    restored=CardFactualPolicy.load(tmp_path/'policy.pt',device='cpu');restored.set_training_mode(False)
    torch.testing.assert_close(p(x,states,starts,deterministic=True)[2],
                               restored(x,states,starts,deterministic=True)[2])


def test_full65_checkpoint_preserves_policy_adam_and_counters(tmp_path):
    class Env(gym.Env):
        observation_space=spaces.Box(-np.inf,np.inf,(1547,),np.float32)
        action_space=spaces.Discrete(65)
    torch.set_num_threads(1)
    model=CardFactualPPO(CardFactualPolicy,Env(),policy_kwargs=policy_kwargs(),
        n_steps=8,batch_size=8,n_epochs=1,gamma=1,device='cpu',seed=27)
    model.policy.optimizer.zero_grad()
    sum(p.square().sum() for p in model.policy.parameters()).backward()
    model.policy.optimizer.step();model.num_timesteps=123;model._n_updates=7
    expected=deepcopy(model.policy.optimizer.state_dict())
    model.save(tmp_path/'model.zip')
    loaded=CardFactualPPO.load(tmp_path/'model.zip',device='cpu')
    assert tree_equal(model.policy.state_dict(),loaded.policy.state_dict())
    assert tree_equal(expected,loaded.policy.optimizer.state_dict())
    assert (loaded.num_timesteps,loaded._n_updates)==(123,7)
    assert loaded.action_space.n==65 and loaded.card_contract==action65.contract()
    with pytest.raises(ValueError):
        CardFactualPolicy(Env.observation_space,spaces.Discrete(63),lambda _:3e-5)


def test_old63_supervision_not_silently_used_by65_view():
    with pytest.raises(ValueError,match='Legacy63'):Action65View(audit_feedback=True)
