from soku_rl.rl.behavior_decisions import BehaviorDecisions,nonattack_choice
from test_attack_decisions import entry,row as base_row,ref,hurt
from soku_rl.env.encoding import encode_action


def row(f,entries=(),events=(),keys=None):
    value=base_row(f,entries,events)
    if keys is None:
        keys=(0,)*8
        if entries:
            command=entries[-1].get('command')
            if command=='4move':keys=(-1,0,0,0,0,0,0,0)
            elif command=='8D':keys=(0,1,0,0,0,1,0,0)
            elif command=='66':keys=(1,0,0,0,0,1,0,0)
            elif command=='623B':keys=(0,0,0,1,0,0,0,0)
    value['proposed']=[encode_action(keys),encode_action((0,)*8)]
    return value


def move(f,identity=1,command='4move',key=2):
    e=entry(f,identity,helper='key_on',args=[key],command=command)
    e['facing']=1
    return e


def test_defense_intent_and_native_block_are_separate():
    index=BehaviorDecisions('g','train',ref(0))
    index.append(row(0,[move(0)]),ref(1))
    index.append(row(1,events=[dict(kind='BLOCK_LOW_RESOLUTION',defender_seat=0,frame=2)]),ref(2))
    result=index.finish();decision=result['decisions'][0]
    assert decision['category']=='defense'
    assert decision['native_acceptance']=='NOT_INFERRED'
    assert decision['outcome']['block_count']==1
    assert result['counts']['observed_block_intervals']==1


def test_d_movement_and_dash_are_preserved_without_attack():
    index=BehaviorDecisions('g','train',ref(0))
    for f in range(12):
        calls=[move(f,command='8D',key=7)] if f==10 else []
        if f==11:calls=[entry(f,2,helper='lvr66',args=[],command='66')]
        index.append(row(f,calls),ref(f+1))
    result=index.finish()
    assert result['counts']['decisions_by_category']=={'d_movement':2}
    assert len(result['starts'])==8
    assert [n['frame'] for n in result['starts'][:4]]==[10,7,4,1]


def test_already_held_direction_is_maintenance_not_thousands_of_choices():
    e=move(0);e['requested'][2]=1
    assert nonattack_choice(e)==(None,'ALREADY_HELD_NOT_NEW_CHOICE')
    index=BehaviorDecisions('g','train',ref(0));index.append(row(0,[e]),ref(1))
    result=index.finish()
    assert not result['decisions'] and not result['unresolved_intents']


def test_passive_block_feedback_never_becomes_an_active_choice():
    index=BehaviorDecisions('g','train',ref(0))
    index.append(row(0,events=[dict(kind='BLOCK_HIGH_RESOLUTION',defender_seat=0,frame=1)]),ref(1))
    assert not index.finish()['decisions']


def test_attack_remains_identical_and_ends_previous_defense_interval():
    index=BehaviorDecisions('g','train',ref(0));index.append(row(0,[move(0)]),ref(1))
    index.append(row(1,[entry(1,2)],events=[hurt(2)]),ref(2))
    defense,attack=index.finish()['decisions']
    assert defense['category']=='defense' and not defense['outcome']['received_hit']
    assert defense['outcome']['end_input_frame_exclusive']==1
    assert attack['category']=='attack' and attack['outcome']['received_hit']


def test_raw_back_direction_uses_facing_but_does_not_claim_guard():
    back=move(0,command=None);back['choice']=None
    assert nonattack_choice(back)[0]=='defense'
    back['facing']=-1
    assert nonattack_choice(back)[0]=='movement'


def test_unchanged_reset_not_a_neutral_decision():
    e=entry(0,helper='key_reset',args=[],command=None,choice=None)
    assert nonattack_choice(e)==(None,'UNCHANGED_RESET_MAINTENANCE')
    e['requested'][3]=1
    assert nonattack_choice(e)[0]=='neutral'


def test_periodic_clear_then_reassert_same_back_direction_is_not_new_choice():
    index=BehaviorDecisions('g','train',ref(0))
    for f in range(10):
        release=entry(f,f*2+1,helper='key_reset',args=[],command=None,choice=None)
        release['requested'][2]=1
        index.append(row(f,[release,move(f,f*2+2)]),ref(f+1))
    result=index.finish()
    assert result['counts']['decisions_by_category']=={'defense':1}
    assert result['counts']['maintenance']['FRAME_KEY_MAINTENANCE_NOT_NEW_CHOICE']==19


def test_composite_direction_and_d_calls_are_one_control_choice():
    index=BehaviorDecisions('g','train',ref(0))
    index.append(row(0,[move(0,1,'8D',key=1),move(0,2,'8D',key=7)]),ref(1))
    result=index.finish()
    assert result['counts']['decisions_by_category']=={'d_movement':1}
    assert len(result['decisions'][0]['source_entries'])==2


def test_interrupted_defense_not_falsely_labeled_safe_or_complete():
    index=BehaviorDecisions('g','train',ref(0))
    index.append(row(0,[move(0)]),ref(1))
    outcome=index.finish(complete=False)['decisions'][0]['outcome']
    assert outcome['received_hit'] is None and not outcome['interval_complete']
    assert outcome['end_reason']=='CAPTURE_INCOMPLETE'


def test_all_categories_are_emitted_in_one_per_game_index_without_cap():
    index=BehaviorDecisions('g','train',ref(0))
    neutral=entry(3,4,helper='key_reset',args=[],command=None,choice=None)
    neutral['requested'][7]=1
    for f in range(120):
        phase=f%4
        if phase==0:call=entry(f,f+1)
        elif phase==1:call=move(f,f+1)
        elif phase==2:call=move(f,f+1,'8D',key=7)
        else:
            call=dict(neutral,frame=f,entry_id=f+1)
        index.append(row(f,[call]),ref(f+1))
    result=index.finish()
    assert result['counts']['decisions']==120
    assert result['counts']['decisions_by_category']==dict(attack=30,defense=30,d_movement=30,neutral=30)
    assert all(d['outcome']['interval_complete'] for d in result['decisions'])
