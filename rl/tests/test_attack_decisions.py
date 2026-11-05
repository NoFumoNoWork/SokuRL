import pytest
from soku_rl.rl.attack_decisions import AttackDecisions,attack_choice


def ref(f):return dict(frame=f,digest=f'digest-{f}')
def entry(f,identity=1,helper='lvr623',args=None,command='623B',choice=1,held=False):
    requested=[0]*8;requested[5]=int(held)
    return dict(frame=f,entry_id=identity,helper=helper,arguments=[5] if args is None else args,
        command=command,choice=choice,requested=requested,source='01_marisa_main.ai',line=100)
def row(f,entries=(),events=()):
    return dict(frame=f,states=[dict(segment=7)]*2,source_intents=[list(entries),[]],events=list(events))
def hurt(f,seat=0):
    return dict(kind='HIT_RESOLUTION',frame=f,defender_seat=seat,hp_before=10000,hp_after=9500)


def test_decision_not_animation_or_acceptance_and_exact_pre_input_frames():
    index=AttackDecisions('g','train',ref(0))
    for f in range(12):
        events=[dict(kind='ACTION_TRANSITION',frame=f+1,accepted=True,action_after=600)]
        index.append(row(f,[entry(f)] if f==10 else [],events),ref(f+1))
    result=index.finish()
    assert len(result['decisions'])==1
    assert [n['frame'] for n in result['starts']]==[10,7,4,1]
    assert [n['event_offset'] for n in result['starts']]==[0,-3,-6,-9]
    assert len({n['decision_id'] for n in result['starts']})==1
    assert result['decisions'][0]['native_acceptance']=='NOT_INFERRED_FROM_DECISION'


def test_no100_cap_and_no_missing_attack_decisions():
    index=AttackDecisions('g','train',ref(0))
    for f in range(160):index.append(row(f,[entry(f,f)] if f>=9 else []),ref(f+1))
    result=index.finish()
    assert len(result['decisions'])==151 and len(result['starts'])==604


def test_first_frame_decision_is_kept_without_fabricating_history():
    index=AttackDecisions('g','train',ref(0));index.append(row(0,[entry(0)]),ref(1))
    result=index.finish()
    assert len(result['starts'])==1
    assert result['decisions'][0]['missing_offsets']==[-3,-6,-9]


def test_self_hurt_interval_is_next_own_decision_not_opponent_or_animation():
    index=AttackDecisions('g','train',ref(0))
    index.append(row(0,[entry(0)],events=[hurt(1)]),ref(1))
    index.append(row(1,[entry(1,2)],events=[hurt(2,seat=1)]),ref(2))
    index.append(row(2,events=[dict(kind='BLOCK_HIGH_RESOLUTION',defender_seat=0)]),ref(3))
    first,second=index.finish()['decisions']
    assert first['outcome']['received_hit'] is True and first['outcome']['hp_damage']==500
    assert first['outcome']['end_input_frame_exclusive']==1
    assert first['outcome']['first_hit_native_frame']==1
    assert second['outcome']['received_hit'] is False
    assert second['outcome']['end_reason']=='NATIVE_KO'


def test_unmapped_attack_press_is_kept_but_already_held_is_not_new_choice():
    fresh=entry(0,helper='key_on',command=None,choice=None)
    assert attack_choice(fresh)==(True,'LUA_NEW_ATTACK_PRESS')
    assert attack_choice(entry(0,helper='key_on',held=True))[0] is False
    index=AttackDecisions('g','train',ref(0));index.append(row(0,[fresh]),ref(1))
    assert index.finish()['decisions'][0]['source_entry']['command'] is None


def test_same_frame_distinct_decisions_are_all_retained_with_shared_outcome_scope():
    index=AttackDecisions('g','train',ref(0))
    index.append(row(0,[entry(0,1),entry(0,2)],events=[hurt(1)]),ref(1))
    result=index.finish()
    assert len(result['decisions'])==2 and len(result['starts'])==2
    assert all(d['same_frame_decision_count']==2 and d['outcome']['received_hit'] for d in result['decisions'])


def test_unresolved_helper_is_not_guessed_and_incomplete_negative_outcome_is_unknown():
    index=AttackDecisions('g','train',ref(0))
    index.append(row(0,[entry(0),entry(0,2,helper='unknown',args=[],choice=None,command=None)]),ref(1))
    result=index.finish(complete=False)
    assert len(result['unresolved_intents'])==1
    assert result['decisions'][0]['outcome']['received_hit'] is None


def test_bad_time_or_duplicate_identity_rejected():
    index=AttackDecisions('g','train',ref(0))
    with pytest.raises(ValueError,match='current decision frame'):index.append(row(0,[entry(1)]),ref(1))
    index=AttackDecisions('g','train',ref(0));index.append(row(0,[entry(0)]),ref(1))
    with pytest.raises(ValueError,match='Duplicate'):index.append(row(1,[entry(1)]),ref(2))


def test_two_seats_have_separate_decision_and_hurt_intervals():
    index=AttackDecisions('g','validation',ref(0))
    record=row(0,[entry(0)],events=[hurt(1,seat=1)])
    record['source_intents'][1]=[entry(0)]
    index.append(record,ref(1));result=index.finish()
    assert len({d['decision_id'] for d in result['decisions']})==2
    assert [d['outcome']['received_hit'] for d in result['decisions']]==[False,True]
