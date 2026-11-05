import numpy as np
import pytest
from audit_guard_context import Match,FRAME
from test_settled_combos import hit
from soku_rl.policy.action63 import INDEX


def test_actual_event_ledger_matches_terminal_hp_without_time_gap_rules():
    m=Match(0);obs=np.zeros(1481,np.float32)
    entry=dict(kind='ACTION_TRANSITION',segment=2,frame=1,order=1,attacker_seat=0,
        action_after=300,accepted=True,native_input_scope=1,lineage='DIRECT',attack_instance=10)
    row=dict(learner_seat=0,segment=2,frame_after=4,events=[entry,hit(order=2)])
    m.observe(row,obs,INDEX['5A'],True,False)
    result=m.finish(dict(frame=4,learner_seat=0,reward_parts=dict(damage_dealt=100,damage_taken=0)))
    assert result['actual_native_attack_entries']==1 and result['hit_roots']==1
    assert result['native_chains_including_single_hit']==1 and result['multi_hit_combos']==0
    assert result['native_root_actions']['300']['damage']==100
    with pytest.raises(ValueError,match='HP damage'):
        m.finish(dict(frame=4,learner_seat=0,reward_parts=dict(damage_dealt=999,damage_taken=0)))


def test_missing_frames_or_episode_start_are_rejected_not_filled():
    obs=np.zeros(1481,np.float32);row=dict(learner_seat=0,segment=2,frame_after=4,events=[])
    with pytest.raises(ValueError,match='episode-start'):Match(0).observe(row,obs,INDEX['5move'],False,False)
    row['frame_after']=8
    with pytest.raises(ValueError,match='frame gap'):Match(0).observe(row,obs,INDEX['5move'],True,False)
