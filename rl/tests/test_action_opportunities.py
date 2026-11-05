import pytest
from soku_rl.policy.action_opportunities import SCHEMA, CONTEXT_FIELDS, context_key, get_action_opportunities


def state(**changes):
    value=dict(frame=100,character=0,action=300,input_ready=True,sequence=0,subsequence=0,elapsed=0,
        frame_flags=0x20,hitstop=0,time_stop=0,airborne=False,untech=0,spirit=1000,hp=10000,
        facing=1,x=400.,y=0.,speed_x=0.,speed_y=0.,weather=21,skill_levels=[0]*16,
        opponent_action=0,opponent_x=440.,opponent_y=0.,opponent_hp=10000,native_action={},
        input_prefix_sha256='a'*64,adapter='tested')
    return dict(value,**changes)


@pytest.mark.parametrize('changes,expected',[
    ({'action':0},'FREE'),({},'CANCEL'),({'frame_flags':0},'LOCKED'),
    ({'frame_flags':0x200000},'CANCEL'),({'hitstop':8},'LOCKED'),
    ({'time_stop':8},'LOCKED'),({'action':158},'LOCKED')])
def test_structural_windows_are_not_complete_legality(changes,expected):
    result=get_action_opportunities(state(**changes),candidates=['5A','28'])
    assert result['window']['type']==expected
    assert result['unknown']==['5A','28']
    assert result['next_opportunity']['start_frame'] is None


def record(s,kind='CANCEL',outcome='ACCEPTED_EXPECTED_ACTION'):
    return dict(id='test',context_key=context_key(s),successor='5B',outcome=outcome,
        classification=kind,command_frames=4,first_button_offset=0,accepted_delay=1,accepted_action=400)


def test_exact_fixture_positive_does_not_generalize_to_missing_input_or_resource():
    s=state();r=dict(schema=SCHEMA,commands=['5B','5C'],records=[record(s)])
    assert get_action_opportunities(s,registry=r)['known_submittable']==['5B']
    assert get_action_opportunities(state(spirit=900),registry=r)['known_submittable']==[]
    del s['input_prefix_sha256']
    assert get_action_opportunities(s,registry=r)['known_submittable']==[]


def test_buffered_acceptance_is_not_current_execution_permission():
    s=state(hitstop=4);r=dict(schema=SCHEMA,commands=['5B'],records=[record(s,'BUFFERED_CANCEL')])
    result=get_action_opportunities(s,registry=r)
    assert result['candidates'][0]['preinput_verified']
    assert result['candidates'][0]['legal_now']=='UNKNOWN'
    assert result['decision_opportunity']


def test_failure_or_conflicting_trials_not_silently_illegal_or_legal():
    s=state();r=dict(schema=SCHEMA,commands=['5B'],records=[record(s,outcome='NO_ACCEPTANCE_OBSERVED')])
    assert get_action_opportunities(s,registry=r)['unknown']==['5B']
    r['records'].append(record(s))
    assert get_action_opportunities(s,registry=r)['candidates'][0]['evidence']=='CONFLICT'


def test_recovery_end_requires_observed_transition_not_untech_timer_guess():
    assert get_action_opportunities(state(action=0),previous_state=state(action=300))['window']['type']=='RECOVERY_END'
    assert get_action_opportunities(state(action=50,untech=0))['window']['type']=='LOCKED'


def test_current_field_coverage_and_invalid_inputs():
    assert context_key(state()) is not None
    for field in CONTEXT_FIELDS:
        s=state();del s[field]
        assert context_key(s) is None
    with pytest.raises(ValueError):get_action_opportunities(state(x=float('nan')))
    with pytest.raises(ValueError):get_action_opportunities(state(),candidates=['5A','5A'])


def test_idle_cancel_flag_does_not_prove_global_input_ready():
    s=state(action=0);del s['input_ready']
    assert get_action_opportunities(s)['window']['type']=='UNKNOWN'
    assert get_action_opportunities(dict(s,input_ready=False))['window']['type']=='LOCKED'
