import gzip
import json
from pathlib import Path

import pytest

from soku_rl.rl.actual_execution import ActualExecution


def ref(frame):
    return dict(frame=frame, digest=str(frame))


def transition(frame, before, after, root=1, order=1, seat=0):
    return dict(kind='ACTION_TRANSITION', frame=frame, segment=1, order=order,
                attacker_seat=seat, action_before=before, action_after=after,
                attack_instance=root, accepted=True, independent_action_instance=root,
                attack_start_evidence='NATIVE_INPUT_ACCEPTED_ACTION_INSTANCE')


def append(index, events):
    index.append(dict(frame=index.frame, events=events, consumed=[[0]*8, [0]*8]), ref(index.frame+1))


def test_one_actual_start_not_held_frames_or_unaccepted_attempt():
    index=ActualExecution('g','train',ref(0))
    event=transition(1,0,300)
    append(index,[event])
    append(index,[])
    rejected=transition(3,300,301,root=2)
    rejected.update(accepted=False,independent_action_instance=None)
    append(index,[rejected])
    result=index.finish()
    assert result['counts']['decisions_by_category']=={'attack':1}
    assert result['decisions'][0]['missing_offsets']==[-3,-6,-9]


def test_jump_flight_turn_share_segment_exit_attack_closes():
    index=ActualExecution('g','train',ref(0))
    append(index,[transition(1,0,208)])
    append(index,[transition(2,208,214,root=2)])
    append(index,[])
    append(index,[transition(4,214,306,root=3)])
    result=index.finish()
    assert result['counts']['decisions_by_category']=={'continuous_mobility':1,'attack':1}
    item=result['decisions'][0]
    assert [p['action_id'] for p in item['phases']]==[208,214]
    assert item['end_input_frame_exclusive']==3


def test_multihit_combo_roots_and_received_hit_not_interruption():
    index=ActualExecution('g','train',ref(0))
    append(index,[transition(1,0,400)])
    for frame in (2,3):
        event=dict(kind='HIT_RESOLUTION',hit_or_block='HIT',frame=frame,segment=1,
                   order=1,attacker_seat=0,defender_seat=1,attack_instance=1,lineage='DIRECT',
                   hp_before=1000,hp_after=900,native_combo_id=1)
        append(index,[event])
    result=index.finish()
    assert result['combos'][0]['hits']==2
    assert result['combos'][0]['distinct_known_attacks']==1
    assert result['decisions'][0]['outcome']['damage']==200
    assert result['decisions'][0]['outcome']['interruption']=='UNKNOWN'


def test_partial_interval_and_duplicate_rejected():
    index=ActualExecution('g','train',ref(0))
    event=transition(1,0,300)
    with pytest.raises(ValueError,match='Duplicate native transition'):
        append(index,[event,event])
    index=ActualExecution('g','train',ref(0))
    append(index,[event])
    assert index.finish(complete=False)['decisions'][0]['outcome']['received_hit'] is None


@pytest.mark.parametrize('lineage,known', [('DIRECT',True),('CHILD',True),
    ('CREATOR_VERIFIED',True),('CREATOR_CANDIDATE',False),('UNKNOWN',False)])
def test_contact_root_requires_provenance_not_only_matching_integer(lineage,known):
    index=ActualExecution('g','train',ref(0))
    append(index,[transition(1,0,410)])
    append(index,[dict(kind='HIT_RESOLUTION',hit_or_block='HIT',frame=2,segment=1,
        order=1,attacker_seat=0,defender_seat=1,attack_instance=1,lineage=lineage,
        hp_before=1000,hp_after=900,native_combo_id=1)])
    assert (index.contacts[0]['activation_id'] is not None)==known


def test_real_one_game_counts_if_available():
    path=Path(__file__).resolve().parents[1]/'runs/strategy-choice-one-game-20261026/native/execution.jsonl.gz'
    if not path.exists():
        pytest.skip('Local real-game evidence is external to Git')
    index=ActualExecution('real','train',ref(0))
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            index.append(dict(frame=row['frame'],events=row['native_events'],
                              consumed=row['consumed_inputs']),ref(row['frame']+1))
    result=index.finish()
    attacks=[d for d in result['decisions'] if d['category']=='attack']
    assert [sum(d['seat']==s for d in attacks) for s in (0,1)]==[190,118]
    assert len(result['combos'])==28
    assert result['counts']['multi_hit_combos']==6
