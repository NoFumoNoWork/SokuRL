"""Approved typo compatibility and source-proven dash attack projections."""
import copy
from types import SimpleNamespace

import pytest

from soku_rl.policy.action63 import INDEX
from soku_rl.policy.god.source_nodes import ObservedNodeTeacher
from soku_rl.rl.action63_teacher import (
    LEGACY, Action63DAgger, forward_dash_attack_target, project_target, source_operation_target,
)
from soku_rl.env.observation.shared_native import SCHEMA
from test_teacher_continuous import teacher, packet, install_decision, MASK


@pytest.mark.parametrize('button','ABC')
def test_dash_projection(button):
    choice=next(i for i,e in enumerate(LEGACY) if e['name']=='tap6D'+button)
    assert project_target(choice*4,1)[0]==INDEX['66'+button]
    assert project_target(choice*4+1,1)[0] is None


def row(facing=1):
    choice=next(i for i,e in enumerate(LEGACY) if e['name']=='tap6DA')
    common=dict(frame=4,plan_id=3,facing=facing,reason='SOURCE_ENTRY_AND_EXECUTOR_PROGRAM_MATCH')
    return dict(frame=4,execution_label=0,source_calls=[
        dict(common,helper='key_on',arguments=[3 if facing==1 else 2]),
        dict(common,helper='key_event2',arguments=[7,4],valid=True,choice=choice)])


@pytest.mark.parametrize('facing',[-1,1])
def test_forward_source_is_admitted_not_fabricated_native_acceptance(facing):
    advice=row(facing);actor=SimpleNamespace(serial=3,pending={})
    guide=SimpleNamespace(attack_requests=True,actors={0:actor},
        is_decision_boundary=lambda frame,boundary:boundary)
    admitted=Action63DAgger._admit(guide,0,advice,True)
    assert project_target(admitted['finite_source_target'],1)[0]==INDEX['66A']
    assert 'not_identical_input_or_native_acceptance' in admitted['teacher_target_scope']


@pytest.mark.parametrize('mutation',['stale','back','invalid','tail_reset','no_execution','no_pending'])
def test_ambiguous_or_stale_dash_is_not_admitted(mutation):
    advice=copy.deepcopy(row());actor=SimpleNamespace(serial=3,pending={})
    if mutation=='stale':advice['source_calls'][0]['frame']=0
    if mutation=='back':advice['source_calls'][0]['arguments']=[2]
    if mutation=='invalid':advice['source_calls'][1]['valid']=False
    if mutation=='tail_reset':advice['source_calls'].append(dict(advice['source_calls'][0],helper='key_reset'))
    if mutation=='no_execution':advice['execution_label']=None
    if mutation=='no_pending':actor.pending=None
    assert forward_dash_attack_target(advice,actor) is None


def test_only_approved_typo_gets_nil_and_does_not_alias_character():
    template=teacher()
    actor=ObservedNodeTeacher(template.package,template.script,17,template.interface,
        initial_action=template.initial_action,allow_hitstop_replan=True,known_nil_typo=True)
    install_decision(actor,b'if enemy_cahr~=nil then error("not nil") end; key_reset();wait(1)')
    result=actor.query(packet(0),schema=SCHEMA,trusted_boundary=True,legal_actions=MASK)
    assert result['reason']=='TRUSTED_INPUT_CANDIDATE'
    actor=ObservedNodeTeacher(template.package,template.script,17,template.interface,
        initial_action=template.initial_action,allow_hitstop_replan=True,known_nil_typo=True)
    install_decision(actor,b'if another_unknown_global==9 then key_event(ACT_A) end')
    result=actor.query(packet(0),schema=SCHEMA,trusted_boundary=True,legal_actions=MASK)
    assert result['reason']=='UNTRUSTED_DECISION_DEPENDENCY'
    assert 'another_unknown_global' in result['detail']


def operation(code):
    template=teacher()
    actor=ObservedNodeTeacher(template.package,template.script,17,template.interface,
        initial_action=template.initial_action,allow_hitstop_replan=True,
        known_nil_typo=True,capture_wait=True)
    install_decision(actor,code)
    obs=packet(0)
    result=actor.query(obs,schema=SCHEMA,trusted_boundary=True,legal_actions=MASK)
    return actor,result


@pytest.mark.parametrize('code,name',[
    (b'key_resetEX();yield()', '5move'),
    (b'key_reset();key_on(ACT_D);key_resetEX();yield()', '5move'),
    (b'key_reset();key_on(ACT_RIGHT);yield()', '6move'),
    (b'key_reset();key_on(ACT_DOWN);key_on(ACT_LEFT);yield()', '1move'),
    (b'key_reset();key_on(ACT_D);key_on(ACT_UP);yield()', '8D'),
    (b'key_reset();key_on(ACT_RIGHT);key_event(ACT_D)', '6D'),
    (b'key_reset();key_on(ACT_D);key_reset();lvr44()', '44'),
])
def test_current_operations_map_without_fixed_duration_claim(code,name):
    actor,advice=operation(code)
    target,reason=source_operation_target(advice,actor)
    assert project_target(target,1)[0]==INDEX[name]
    assert reason.startswith('SOURCE_')


@pytest.mark.parametrize('code',[
    b'key_reset();key_on(ACT_D);yield()',
    b'key_reset();key_on(ACT_B);yield()',
    b'key_reset();key_on(ACT_D);yield();lvr236(ACT_B)',
    b'key_reset();wait(3)',
])
def test_no_bare_D_attack_or_future_helper_guess(code):
    actor,advice=operation(code)
    assert source_operation_target(advice,actor) is None


@pytest.mark.parametrize('name',['tap4D','tap6D','tap8D'])
def test_short_D_intent_projection(name):
    index=next(i for i,e in enumerate(LEGACY) if e['name']==name)
    assert project_target(index*4,1)[0]==INDEX[name[3:]]
