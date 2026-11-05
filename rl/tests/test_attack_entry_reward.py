import copy

import numpy as np
import pytest

from soku_rl.rl.attack_entry_reward import AttackEntryReward,AttackEntryRewardConfig
from soku_rl.rl.action63 import Action63View
from soku_rl.rl.danger_commands import DangerCommandView
from test_intent_acceptance import event


def native(frame=1,root=42,**changes):
    return dict(dict(event(300),frame=frame,segment=1,attack_instance=root),**changes)


def test_200_unsuccessful_decisions_cost_half_terminal_unit():
    ledger=AttackEntryReward(AttackEntryRewardConfig());total=0
    for frame in range(1,201):
        ledger.decision(attack=True,forced=False)
        total+=ledger.step([],0,frame,1)['normalized_reward']
    assert total==pytest.approx(-.5)
    assert ledger.summary()['attempt_cost_hp']==5000


def test_attack_animation_without_hit_gives100_once_not_net100():
    ledger=AttackEntryReward(AttackEntryRewardConfig())
    ledger.decision(attack=True,forced=False)
    row=ledger.step([native(),native()],0,1,1)
    assert row['attempt_cost_hp']==-25 and row['entry_reward_hp']==100
    assert row['normalized_reward']==pytest.approx(.0075)
    assert ledger.summary()['entries']==1
    assert ledger.step([native(frame=2)],0,2,1)['entry_reward_hp']==0


def test_buffered_entry_after_program_end_is_not_rejected_or_dropped():
    ledger=AttackEntryReward(AttackEntryRewardConfig())
    ledger.decision(attack=True,forced=False)
    assert ledger.step([],0,1,1)['normalized_reward']==-.0025
    assert ledger.step([],0,2,1)['normalized_reward']==0
    assert ledger.step([native(frame=3)],0,3,1)['normalized_reward']==.01


def test_same_action_id_new_native_instance_can_be_next_AA():
    ledger=AttackEntryReward(AttackEntryRewardConfig())
    ledger.step([native()],0,1,1)
    second=native(frame=2,root=43,action_before=300,action_after=300)
    assert ledger.step([second],0,2,1)['entry_reward_hp']==100


@pytest.mark.parametrize('change',[dict(accepted=False),dict(native_input_scope=None),
    dict(lineage='CHILD'),dict(attacker_seat=1),dict(action_after=150),
    dict(action_after=214),dict(kind='OBJECT_CREATED'),dict(attack_instance=None)])
def test_no_reward_for_false_passive_movement_other_seat_objects_or_unknown_identity(change):
    ledger=AttackEntryReward(AttackEntryRewardConfig())
    row=ledger.step([native(**change)],0,1,1)
    assert row['entry_reward_hp']==0


def test_movement_forced_continuation_and_hold_ticks_do_not_charge():
    ledger=AttackEntryReward(AttackEntryRewardConfig())
    ledger.decision(attack=False,forced=False)
    ledger.decision(attack=True,forced=True)
    assert ledger.step([],0,1,1)['normalized_reward']==0
    ledger.decision(attack=True,forced=False)
    ledger.step([],0,2,1)
    for frame in range(3,52):
        ledger.decision(attack=True,forced=True)
        assert ledger.step([],0,frame,1)['normalized_reward']==0
    assert ledger.summary()['attempts']==1


def test_reset_clears_dedupe_and_totals_and_rejects_stale_event_epoch():
    ledger=AttackEntryReward(AttackEntryRewardConfig())
    ledger.step([native()],0,1,1)
    ledger.reset()
    assert ledger.step([native()],0,1,1)['entry_reward_hp']==100
    with pytest.raises(RuntimeError):ledger.step([native(frame=2)],0,2,2)


@pytest.mark.parametrize('kwargs',[dict(attempt_hp=-1),dict(entry_hp=float('nan')),dict(scale_hp=0)])
def test_invalid_config_refused(kwargs):
    with pytest.raises(ValueError):AttackEntryRewardConfig(**kwargs)


def test_reward_reaches_frame_array_and_terminal_summary_before_ledger_reset(monkeypatch):
    monkeypatch.setattr(DangerCommandView,'_observe_native',lambda *args:None)
    ledger=AttackEntryReward(AttackEntryRewardConfig())
    ledger.decision(attack=True,forced=False)
    view=object.__new__(Action63View)
    view.__dict__.update(subframe=1,frames=4,forced=[False],controllers=[],
        audit_feedback=False,attack_entry_ledgers=[ledger])
    info=dict(native_combat_events=[native()],learner_seat=0,frame=1,segment=1,
        episode=dict(r=-.7,l=1),combat_reward_summary=dict(damage_dealt=100))
    original=copy.deepcopy(info)
    rewards=np.array([-.7],np.float32)
    Action63View._observe_native(view,None,rewards,np.array([True]),[info])
    assert rewards[0]==pytest.approx(-.6925)
    assert info['episode']['r']==pytest.approx(-.6925)
    assert info['combat_reward_summary']['damage_dealt']==original['combat_reward_summary']['damage_dealt']
    assert info['combat_reward_summary']['attack_entry_bonus']==100
    assert info['attack_entry_reward_summary']['attempts']==1
    assert ledger.summary()['attempts']==ledger.summary()['entries']==0
