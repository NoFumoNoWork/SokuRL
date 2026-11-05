"""Explicit acquisition/parser distinction. Synthetic fixtures, no game launch."""
from dataclasses import replace

import pytest

from soku_rl.env.encoding import encode_action
from soku_rl.env.observation.shared_native import SCHEMA
from soku_rl.policy.god.continuous import ContinuousSourceTeacher, ExecutionReceipt
from soku_rl.policy.god.native_feedback import NativeTeacherFeedback
from test_teacher_continuous import teacher, packet, install_decision, MASK
from test_teacher_native_wiring import events
from test_teacher_shared_native import native_example
from test_intent_acceptance import event
from test_node_dagger import setup


def join_case(version=2, *, kind='sample', keys=(0,)*8, hitstop=3, passive=False):
    actor=teacher();actor.serial=1
    action=actor.interface.action(encode_action(keys));actor.pending=dict(candidate=action)
    stream=events(1,keys)
    if kind=='sample':stream=[e for e in stream if e['kind']=='NATIVE_INPUT_SAMPLE']
    elif kind=='missing':stream=[e for e in stream if e['kind']!='NATIVE_INPUT_SAMPLE']
    elif kind=='duplicate':stream += [dict(next(e for e in stream if e['kind']=='NATIVE_INPUT_SAMPLE'),order=99)]
    elif kind=='conflict':
        stream=[dict(e,native_inputs_before=(0,0,1,0,0,0,0,0)) if e['kind']=='NATIVE_INPUT_SCOPE' else e for e in stream]
    elif kind=='wrong':
        stream=[dict(e,native_inputs_before=(0,0,1,0,0,0,0,0)) if e['kind']=='NATIVE_INPUT_SAMPLE' else e for e in stream]
    current=native_example(1);current.players[0]['hitstop']=hitstop
    if passive:stream.append(dict(event(50),frame=1,native_input_scope=0))
    join=NativeTeacherFeedback(actor.interface,0,7,initial_facing=1,proof_version=version)
    return join.observe(1,stream,action,actor,current)


def test_matching_sample_during_hitstop_does_not_claim_parser_or_acceptance():
    receipt,boundary,evidence=join_case()
    assert receipt.sample_verified and receipt.sample_index==1 and boundary
    assert receipt.hitstop_wait and not receipt.interrupted
    assert not receipt.consumed and receipt.poll_index is None and not receipt.accepted
    assert evidence['samples'][0]['matches'] and evidence['scopes']==[]
    assert not evidence['parser_scope_verified']


def test_legacy_hitstop_and_scope_requirements_unchanged():
    receipt,boundary,evidence=join_case(1)
    assert receipt.proof_version==1 and not receipt.sample_verified
    assert not receipt.consumed and receipt.interrupted and not boundary
    assert 'proof_version' not in evidence


@pytest.mark.parametrize('kind',['missing','duplicate','wrong','conflict'])
def test_missing_ambiguous_or_conflicting_proof_cannot_open_boundary(kind):
    receipt,boundary,evidence=join_case(kind=kind)
    assert not boundary and not receipt.consumed and not receipt.accepted
    if kind=='conflict':assert receipt.sample_verified and receipt.scope_conflict
    else:assert not receipt.sample_verified and receipt.sample_index is None


def test_real_unscoped_transition_still_interrupts_with_valid_sample():
    receipt,boundary,_=join_case(passive=True)
    assert receipt.sample_verified and receipt.interrupted and not boundary


def test_parsing_alone_does_not_fabricate_action_acceptance():
    receipt,boundary,evidence=join_case(kind='both',hitstop=0)
    assert receipt.sample_verified and receipt.consumed and boundary
    assert evidence['parser_scope_verified'] and not receipt.accepted


def test_native_acceptance_still_requires_existing_scope_and_action_event():
    actor=teacher();actor.serial=1;keys=(0,0,1,0,0,0,0,0)
    action=actor.interface.action(encode_action(keys));actor.pending=dict(candidate=action)
    stream=events(1,keys);stream.insert(1,dict(event(301),frame=1))
    join=NativeTeacherFeedback(actor.interface,0,7,initial_facing=1,proof_version=2)
    receipt,_,evidence=join.observe(1,stream,action,actor,native_example(1))
    assert receipt.sample_verified and receipt.consumed and receipt.accepted
    assert evidence['native_button_action_accepted']
    assert evidence['intent_status']=='UNKNOWN'  # no named intended-program proof


def test_acquisition_and_parser_ordinals_are_distinct():
    actor=teacher();join=NativeTeacherFeedback(actor.interface,0,7,initial_facing=1,proof_version=2)
    action=actor.interface.action(encode_action((0,)*8))
    for frame in (1,2):
        stream=events(frame,(0,)*8)
        if frame==1:stream=[e for e in stream if e['kind']=='NATIVE_INPUT_SAMPLE']
        receipt,_,_=join.observe(frame,stream,action,actor,native_example(frame))
        assert receipt.sample_index==frame
        assert receipt.poll_index==(None if frame==1 else 1)


def test_sample_cannot_be_encoded_as_native_acceptance():
    with pytest.raises(ValueError):
        ExecutionReceipt(0,0,1,None,False,accepted=True,accepted_plan_id=1,
            proof_version=2,sample_verified=True,sample_index=1)


def actor_v2(code=b'key_reset();wait(4);key_event(ACT_A)'):
    original=teacher()
    actor=ContinuousSourceTeacher(original.package,original.script,17,original.interface,
        initial_action=original.initial_action,allow_hitstop_replan=True,input_proof_version=2)
    install_decision(actor,code)
    return actor


def sample_receipt(frame,action,**kw):
    return ExecutionReceipt(frame,action,1,None,False,proof_version=2,
                            sample_verified=True,sample_index=frame+1,hitstop_wait=True,**kw)


def test_wait_advances_from_actual_acquisition_without_parser_or_acceptance():
    actor=actor_v2();previous=None
    for frame in range(6):
        result=actor.query(packet(frame,hitstop=2),schema=SCHEMA,legal_actions=MASK,
            trusted_boundary=frame==0,receipt=None if previous is None else sample_receipt(frame-1,previous))
        previous=result['training_label'];assert previous is not None
        if frame:assert result['reconciliation']['stage']=='ACQUIRED'
    assert actor.serial==1 and actor.counts['acquired']==5
    assert actor.counts['parsed']==actor.counts['accepted']==0


@pytest.mark.parametrize('change,reason',[
    ({'sample_index':4},'INPUT_SAMPLE_GAP'),
    ({'sample_verified':False,'sample_index':None},'INPUT_ACQUISITION_UNPROVEN'),
    ({'scope_conflict':True},'INPUT_ACQUISITION_UNPROVEN'),
    ({'interrupted':True},'NATIVE_INTERRUPT')])
def test_bad_receipt_invalidates_plan_without_substitute(change,reason):
    actor=actor_v2();first=actor.query(packet(0),schema=SCHEMA,legal_actions=MASK,trusted_boundary=True)
    # Frame zero has no previous acquisition ordinal; first confirm one sample.
    second=actor.query(packet(1),schema=SCHEMA,legal_actions=MASK,
                       receipt=sample_receipt(0,first['training_label']))
    receipt=replace(sample_receipt(1,second['training_label']),**change)
    result=actor.query(packet(2),schema=SCHEMA,legal_actions=MASK,receipt=receipt)
    assert result['training_label'] is None and actor.runner is None
    assert actor.reasons[reason]==1


def test_disagreement_and_facing_change_never_advance_old_prefix():
    for facing,reason in ((1,'STUDENT_DIVERGED'),(-1,'FACING_CHANGED')):
        actor=actor_v2();row=actor.query(packet(0),schema=SCHEMA,legal_actions=MASK,trusted_boundary=True)
        wrong=(row['training_label']+10)%90
        result=actor.query(packet(1,facing=facing),schema=SCHEMA,legal_actions=MASK,
                           receipt=sample_receipt(0,wrong))
        assert result['training_label'] is None and actor.reasons[reason]==1


def test_contract_versions_cannot_silently_downgrade():
    actor=actor_v2();row=actor.query(packet(0),schema=SCHEMA,legal_actions=MASK,trusted_boundary=True)
    with pytest.raises(ValueError,match='version mismatch'):
        actor.query(packet(1),schema=SCHEMA,receipt=ExecutionReceipt(0,row['training_label'],1,0,True))


@pytest.mark.parametrize('kwargs',[
    dict(proof_version=True),dict(proof_version=3),dict(proof_version=1,sample_verified=True,sample_index=1),
    dict(proof_version=2,sample_verified=True),dict(proof_version=2,sample_index=1),
    dict(proof_version=2,sample_verified=True,sample_index=True)])
def test_invalid_proof_fields_rejected(kwargs):
    with pytest.raises(ValueError):ExecutionReceipt(0,0,1,None,False,**kwargs)


def test_node_checkpoint_contract_is_versioned_and_legacy_state_rejected():
    guide,_=setup();saved=guide.save_state()
    assert saved['node_input_proof_version']==2
    guide.restore_state(saved)
    del saved['node_input_proof_version']
    with pytest.raises(ValueError,match='contract mismatch'):guide.restore_state(saved)
