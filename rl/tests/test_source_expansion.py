"""Source-backed hold prefixes and decision-boundary scheduling, no game rules."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from soku_rl.env.observation.shared_native import SCHEMA,decode_shared
from soku_rl.policy.god.continuous import ExecutionReceipt
from soku_rl.policy.god.command_intents import intent_catalog
from soku_rl.rl.source_dagger import SourceDAgger
from soku_rl.rl.source_dataset import validate_source_rows
from soku_rl.rl.source_wait import fixed_wait_choice,REASON
from test_teacher_continuous import teacher,packet,install_decision,MASK


def source():
    old=teacher()
    return SourceDAgger(old.package,dict(script=old.script,instruction_limit=200000),
                        old.interface,seed=17,max_bc_steps=0,query_schedule='student_boundary')


def calls():
    result=[]
    for helper,args,line,k in [('key_on',[7],83,[0]*10),
                             ('key_on',[3],84,[0]*7+[1,0,0]),
                             ('wait',[20],97,[0,0,0,1,0,0,0,1,0,0])]:
        result.append(dict(helper=helper,arguments=args,line=line,frame=0,plan_id=1,
            source='@community/01_marisa_main.ai',requested=k,facing=1,is_dir_front=True))
    return result


def test_explicit_fixed_wait_prefix_and_strict_dataset_reload():
    g=source();entries=calls();target,reason=fixed_wait_choice(entries,0,intent_catalog())
    assert reason==REASON and intent_catalog()[target//4]['name']=='6D'
    context=dict(lane=0,episode=1,frame=0,seat=0,valid=True,teacher_action=target,
        student_action=0,teacher_command='6D',actor_source='student',label_source='STUDENT_STATE_DAGGER',
        reason=REASON,teacher_source_calls=entries)
    x=np.zeros((1,3539),np.float32);y=np.array([target],np.int64)
    with pytest.raises(ValueError):validate_source_rows(x,y,[context],g.compiler)
    _,stats=validate_source_rows(x,y,[context],g.compiler,allow_wait_prefix=True)
    assert stats['rows']==1


@pytest.mark.parametrize('kind',['short','offgrid','attack','no_wait','neutral','no_press','stale','compound'])
def test_no_guessed_hold_duration_or_neutral_wait_fallback(kind):
    entries=calls();frame=0
    if kind=='short':entries[-1]['arguments']=[3]
    if kind=='offgrid':frame=1
    if kind=='attack':entries[-1]['requested'][5]=1
    if kind=='no_wait':entries.pop()
    if kind=='neutral':entries[-1]['requested']=[0]*10
    if kind=='no_press':entries=entries[-1:]
    if kind=='stale':entries[0]['frame']=4
    if kind=='compound':entries[0]['helper']='lvr623'
    assert fixed_wait_choice(entries,frame,intent_catalog())[0] is None


def test_new_main_queries_require_4f_boundary_but_perception_keeps_running():
    g=source();old=teacher()
    actor=g.create_actor(old.package,old.script,17,old.interface,initial_action=0,
                         allow_hitstop_replan=True,input_proof_version=2)
    install_decision(actor,b'key_reset();lvr623(ACT_B)')
    g.actors[0]=actor;g.trusted[0]=False
    row=actor.query(packet(0),schema=SCHEMA,trusted_boundary=True,legal_actions=MASK)
    actor.invalidate('TEST_STUDENT_REJECTION')
    for frame in range(1,5):
        native=decode_shared(packet(frame),schema=SCHEMA)
        receipt=ExecutionReceipt(frame-1,0,1,frame-1,True,proof_version=2,
                                 sample_verified=True,sample_index=frame)
        boundary=g.query_boundary(receipt,True,native)
        row=actor.query(packet(frame),schema=SCHEMA,receipt=receipt,
                        trusted_boundary=boundary,legal_actions=MASK)
        assert actor.memory[b'old_bt']==frame
        if frame<4:assert actor.runner is None and row['execution_label'] is None
    assert row['execution_label'] is not None and actor.serial==2


@pytest.mark.parametrize('body',[b'local no_input_operation=true',b'key_resetEX()'])
def test_completed_empty_scan_has_no_training_label_or_failure_invalidation(body):
    g=source();old=teacher()
    actor=g.create_actor(old.package,old.script,17,old.interface,initial_action=0,
                         allow_hitstop_replan=True,input_proof_version=2)
    install_decision(actor,body)
    g.actors[0]=actor;g.trusted[0]=False
    row=actor.query(packet(0),schema=SCHEMA,trusted_boundary=True,legal_actions=MASK)
    before=actor.counts['invalidations']
    result=g._admit(0,row,True)
    assert result['reason']=='NO_SOURCE_ACTION_CHOICE' and result['execution_label'] is None
    assert actor.runner is None and actor.pending is None and not g.samples
    assert actor.counts['invalidations']==before


def test_fixed_wait_capture_and_admission_without_fabricating_future_decisions():
    g=source();old=teacher()
    actor=g.create_actor(old.package,old.script,17,old.interface,initial_action=0,
                         allow_hitstop_replan=True,input_proof_version=2)
    install_decision(actor,b'key_reset();key_on(ACT_D);key_on(ACT_RIGHT);wait(20)')
    g.actors[0]=actor;g.trusted[0]=False
    row=actor.query(packet(0),schema=SCHEMA,trusted_boundary=True,legal_actions=MASK)
    admitted=g._admit(0,row,True)
    assert admitted['finite_source_reason']==REASON
    assert intent_catalog()[admitted['finite_source_target']//4]['name']=='6D'
    assert actor.pending is not None and not actor.pending['done']


def test_schedule_restore_cannot_silently_change_teacher_contract():
    g=source();state=g.save_state();other=source();other.restore_state(state)
    state['source_query_schedule']='legacy_per_frame'
    with pytest.raises(ValueError,match='schedule'):other.restore_state(state)
