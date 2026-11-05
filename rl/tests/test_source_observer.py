"""Synthetic receipts test observer continuity, not native acceptance."""
import pytest

from soku_rl.env.observation.shared_native import SCHEMA
from soku_rl.policy.god.continuous import ExecutionReceipt
from soku_rl.rl.source_observer import ReadOnlyAction63Observer
from test_teacher_continuous import teacher,packet,install_decision,MASK


def make(body):
    template=teacher()
    guide=ReadOnlyAction63Observer(template.package,
        dict(script=template.script,instruction_limit=200000),template.interface,
        seed=17,max_bc_steps=0,query_schedule='student_boundary',
        attack_requests=True,fresh_query_recovery=True)
    actor=guide.create_actor(template.package,template.script,17,template.interface,
        initial_action=template.initial_action,allow_hitstop_replan=True,input_proof_version=2)
    guide.actors[0]=actor;guide.episodes[0]=1;guide.trusted[0]=False
    install_decision(actor,body)
    return guide,actor


def advance(guide,actor,frame,receipt=None,boundary=False):
    advice=actor.query(packet(frame),schema=SCHEMA,receipt=receipt,
        trusted_boundary=boundary,legal_actions=MASK)
    return guide._admit(0,advice,boundary)


def received(actor,frame,action,**kwargs):
    return ExecutionReceipt(frame,action,1,frame,True,proof_version=2,
        sample_verified=True,sample_index=frame+1,**kwargs)


def test_matching_motion_and_wait_survive_without_student_adoption():
    guide,actor=make(b'key_reset();lvr236(ACT_B);wait(12)')
    row=advance(guide,actor,0,boundary=True)
    serial=actor.serial;matching=0
    for frame in range(1,9):
        action=actor.pending['candidate']
        row=advance(guide,actor,frame,received(actor,frame-1,action),frame%4==0)
        assert actor.serial==serial and actor.runner is not None
        assert actor.last_reconciliation['reason'] is None
        matching+=1
        if frame%4:
            assert row.get('finite_source_target') is None
    assert matching==8 and not guide.trusted[0]
    assert not guide.samples and actor.counts['accepted']==0


@pytest.mark.parametrize('fault',['different','missing','interrupt','unproved'])
def test_untrusted_real_input_discards_old_prefix(fault):
    guide,actor=make(b'key_reset();lvr236(ACT_B)')
    advance(guide,actor,0,boundary=True);serial=actor.serial
    action=actor.pending['candidate']
    receipt=received(actor,0,(action+10)%90 if fault=='different' else action,
                     interrupted=fault=='interrupt')
    if fault=='missing':receipt=None
    if fault=='unproved':
        receipt=ExecutionReceipt(0,action,1,None,False,proof_version=2)
    row=advance(guide,actor,1,receipt)
    assert actor.runner is None and actor.pending is None and actor.serial==serial
    assert row.get('finite_source_target') is None
    recovered=advance(guide,actor,2,received(actor,1,actor.initial_action),True)
    assert actor.serial==serial+1 and recovered.get('execution_label') is not None


def test_unmapped_hold_can_be_observed_but_has_no_fabricated_label():
    guide,actor=make(b'key_reset();lvr22h(ACT_C)')
    row=advance(guide,actor,0,boundary=True)
    assert actor.pending is not None
    from soku_rl.rl.action63_teacher import project_target
    assert project_target(row.get('finite_source_target'),1)[0] is None
    assert not guide.samples
    with pytest.raises(RuntimeError,match='read-only'):
        guide.begin_decision(None,None,None)
