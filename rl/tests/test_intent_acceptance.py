"""No game launch: native generic success must not fake command success."""
from types import SimpleNamespace

import pytest

from sokurl_platform.command_input import compile_commands
from soku_rl.env.intent_acceptance import inspect_acceptance,program_intent
from soku_rl.env.v3c import CommandExecution
from soku_rl.policy.god.native_feedback import NativeTeacherFeedback
from soku_rl.env.encoding import encode_action
from test_teacher_continuous import teacher
from test_teacher_native_wiring import events
from test_teacher_shared_native import native_example
from test_teacher_continuous import packet
from soku_rl.rl.command_supervision import StudentCommandTeacher


def event(action,*,bits=0,inputs=(0,0,1,0,0,0,0,0)):
    return dict(kind='ACTION_TRANSITION',frame=2,segment=7,order=2,attacker_seat=0,
        accepted=True,lineage='DIRECT',native_input_scope=12,attack_instance=42,
        action_before=0,action_after=action,command_combination_before=bits,
        native_inputs_before=inputs,buffered_inputs_before=(0,)*8,
        released_inputs_before=(0,)*6)


@pytest.mark.parametrize('command,actual',[('623B',402),('236B',401)])
def test_normal_shot_is_not_requested_skill(command,actual):
    result=inspect_acceptance(event(actual),command)
    assert result['generic_accepted'] and result['status']=='MISMATCH'
    assert result['reason']=='NORMAL_ATTACK_NOT_REQUESTED_SKILL'


def test_recognized_motion_is_not_itself_a_skill_variant_or_success():
    e=event(520,bits=0x200)
    assert inspect_acceptance(e,'623B')['status']=='UNKNOWN'
    assert inspect_acceptance(e,'623B',expected_actions=(520,))['status']=='MATCHED'
    assert inspect_acceptance(e,'623B',expected_actions=(521,))['status']=='MISMATCH'
    assert inspect_acceptance(dict(e,command_combination_before=0x202),'623B',expected_actions=(520,))['status']=='UNKNOWN'
    assert inspect_acceptance(dict(e,command_combination_before=None),'623B')['status']=='UNKNOWN'
    assert inspect_acceptance(event(520,bits=0),'623B',expected_actions=(520,))['status']=='UNKNOWN'


@pytest.mark.parametrize('command',['5A','2B','236B','623C','22B'])
def test_only_single_recipe_not_result_inferred_from_program(command):
    assert program_intent(compile_commands(command))==command


@pytest.mark.parametrize('chain',['AAA','5A 5B'])
def test_first_attack_cannot_validate_a_whole_chain(chain):
    assert program_intent(compile_commands(chain)) is None


def test_command_execution_separates_generic_and_intended_acceptance():
    state=dict(action=0,facing=1,segment=7,frame_flags=0,hitstop=0)
    shot=CommandExecution(compile_commands('623B'),state,intent='623B')
    for frame in range(6):shot.action(frame,state)
    wrong=event(402,inputs=(1,1,0,1,0,0,0,0))
    shot.observe([wrong],0,state)
    assert shot.native_action_accepted and not shot.accepted
    assert shot.acceptance[-1]['status']=='MISMATCH'
    normal=CommandExecution(compile_commands('5A'),state,intent='5A')
    normal.action(0,state);normal.observe([event(301)],0,state)
    assert normal.native_action_accepted and normal.accepted
    other=CommandExecution(compile_commands('5A'),state,intent='5A')
    other.action(0,state);other.observe([dict(event(301),attacker_seat=1)],0,state)
    assert not other.native_action_accepted and not other.accepted


def test_native_feedback_preserves_generic_semantics_but_reports_wrong_intent():
    actor=teacher();actor.serial=1
    keys=(0,0,0,1,0,0,0,0);submitted=actor.interface.action(encode_action(keys))
    actor.pending=dict(candidate=submitted)
    actor.trace.append(dict(command_intents=[dict(valid=True,plan_id=1,frame=0,command='623B')]))
    join=NativeTeacherFeedback(actor.interface,0,7,initial_facing=1)
    stream=events(1,keys)
    stream.insert(1,dict(event(402,inputs=keys),frame=1))
    receipt,_,evidence=join.observe(1,stream,submitted,actor,native_example(1))
    assert receipt.accepted  # real button-attributed setAction, NOT623B success
    assert evidence['native_button_action_accepted']
    assert evidence['intent_status']=='MISMATCH'
    assert evidence['source_intent']=='623B'
    assert evidence['samples'][0]['matches'] and evidence['scopes'][0]['matches']


def test_input_disagreement_is_explained_not_loosened():
    actor=teacher();join=NativeTeacherFeedback(actor.interface,0,7,initial_facing=1)
    receipt,_,evidence=join.observe(1,events(1,(0,)*8),
        actor.interface.action(encode_action((0,0,1,0,0,0,0,0))),actor,native_example(1))
    assert not receipt.consumed and not receipt.accepted
    assert not evidence['samples'][0]['matches'] and not evidence['scopes'][0]['matches']
    assert evidence['intent_status']=='NOT_OBSERVED'


def test_wrong_intent_invalidates_shadow_not_student_control():
    original=teacher();guide=StudentCommandTeacher(original.package,
        dict(script='01_marisa_main.ai'),original.interface,seed=17)
    calls=[]
    def invalidate(reason):
        calls.append(reason);actor.pending=None
    def query(*args,**kwargs):
        assert actor.pending is None
        return dict(training_label=None,reason='FRESH_REPLAN')
    actor=SimpleNamespace(pending=dict(candidate=41),invalidate=invalidate,query=query)
    guide.actors[0]=actor;guide.trusted[0]=True
    receipt=SimpleNamespace(consumed=True,accepted=True,interrupted=False)
    guide.joins[0]=SimpleNamespace(observe=lambda *args:(receipt,True,dict(intent_status='MISMATCH')))
    execution=object();controller=SimpleNamespace(execution=execution)
    view=SimpleNamespace(last_primitive_actions=[41],controllers=[controller],supervision_boundary=False)
    guide.observe(view,0,packet(0),packet(1),False,{})
    assert calls==['NATIVE_INTENT_MISMATCH'] and not guide.trusted[0]
    assert controller.execution is execution  # only student can replace its plan
    assert guide.counts['accepted_frames']==1 and guide.counts['intent_matched_frames']==0
