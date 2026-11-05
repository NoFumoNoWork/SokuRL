"""Causal guard evidence, disjoint original targets and shared Actor updates."""
import copy
import numpy as np
import pytest
import torch
from test_event_choice import episode
from test_recurrent_action63 import model
from soku_rl.rl.combat_branch_bc import branch_episode,BranchBC,GROUPS,ActualRecurrentHistory


def shard(block_frame=10):
    return dict(attacks={'previous':dict(token=[0,0,9])},
        blocks=[dict(event=[0,block_frame,1,0],attack_instance=9,outcome='BLOCK')])


def test_only_past_parent_block_is_guard_supervision_and_no_history_removed():
    original=episode();saved=copy.deepcopy(original)
    result=branch_episode(original,shard())
    assert result['branch_groups'].tolist()==['decision','hit_combo','unlabelled',
        'guard_anchor','decision','decision']
    assert result['obs'] is original['obs']
    for key in ('obs','actions','valid','acceptable_actions'):
        np.testing.assert_array_equal(original[key],saved[key])
    assert branch_episode(original,shard(13))['branch_groups'][3]=='decision'
    assert original['contexts']==saved['contexts']
    bad=shard();bad['attacks']['previous']['token']=[0,1,9]
    with pytest.raises(ValueError):branch_episode(original,bad)


def test_all_three_losses_update_same_actor_not_critic_exclusive():
    m=model();original=episode()
    from soku_rl.rl.action63 import CHARACTER_INDEX
    original['obs'][:,CHARACTER_INDEX]=1
    ep=branch_episode(original,shard());updater=BranchBC(m)
    before={k:v.detach().clone() for k,v in m.policy.state_dict().items()}
    results=updater.step(ep,0,len(ep['obs']))
    assert set(results)==set(GROUPS) and updater.bc.updates==3
    assert sum(r['valid'] for r in results.values())==int(original['valid'].sum())
    assert any(not torch.equal(before[k],v) for k,v in m.policy.state_dict().items()
               if k.startswith('action_net.'))
    for k,v in m.policy.state_dict().items():
        if k.startswith(('value_net.','lstm_critic.','mlp_extractor.value_net.')):
            assert torch.equal(before[k],v)


def test_guard_only_update_has_no_combo_or_general_targets():
    from soku_rl.rl.action63 import CHARACTER_INDEX
    m=model();original=episode();original['obs'][:,CHARACTER_INDEX]=1
    updater=BranchBC(m);results=updater.step(branch_episode(original,shard()),0,6,('guard_anchor',))
    assert set(results)=={'guard_anchor'} and results['guard_anchor']['valid']==1
    assert updater.bc.updates==1


def test_live_history_refresh_uses_actual_observations_without_rng_or_counter_changes():
    from soku_rl.rl.frame_decisions import NativeDurationCallback
    from stable_baselines3.common.callbacks import CallbackList
    m=model();history=ActualRecurrentHistory()
    m.learn(16,callback=CallbackList([NativeDurationCallback(),history]))
    before=torch.get_rng_state().clone();steps=m.num_timesteps;updates=m._n_updates
    history.refresh(m)
    assert torch.equal(before,torch.get_rng_state())
    assert m.num_timesteps==steps and m._n_updates==updates
    assert [len(x) for x in history.histories]==[3,3]
    assert m._last_lstm_states.pi[0].shape==(1,2,256)
