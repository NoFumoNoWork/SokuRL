"""Synthetic 4F supervision seam; all receipts below are test fixtures."""
from types import SimpleNamespace

import numpy as np
import pytest

from soku_rl.policy.god.command_intents import intent_catalog
from soku_rl.policy.god.continuous import ExecutionReceipt
from soku_rl.env.observation.shared_native import SCHEMA
from soku_rl.rl.node_commands import command_for_branch
from soku_rl.rl.node_dagger import NodeDAgger
from test_node_following import make, state
from test_teacher_continuous import MASK


def setup(lanes=1):
    template = make()
    guide = NodeDAgger(template.package, dict(script='01_marisa_main.ai', instruction_limit=200000),
                       template.interface, seed=17, max_bc_steps=0)
    view = SimpleNamespace(current=[state(0) for _ in range(lanes)],
        venv=SimpleNamespace(players=list(range(lanes)), reset_infos=[dict(segment=1) for _ in range(lanes)]),
        controllers=[SimpleNamespace(catalog=intent_catalog(),execution=None) for _ in range(lanes)])
    for lane in range(lanes):guide._start(view,lane)
    return guide,view


def test_disagreeing_student_still_produces_original_dagger_target():
    guide,view = setup()
    offer = guide.advice[0]['node_offer']
    branch = '3A' if offer['recommendation'] == '6A' else '6A'
    action,_ = command_for_branch(offer,branch,guide.compiler)
    target,_ = command_for_branch(offer,offer['recommendation'],guide.compiler)
    actual = np.array([action]);before = actual.copy()
    observation = np.array([[.2,.3,.4]],np.float32)
    guide.begin_decision(view,actual,observation)
    observation[:] = 0
    assert np.array_equal(actual,before)
    assert guide.samples[0]['action'] == target != action
    assert np.allclose(guide.samples[0]['observation'].unpack(),[.2,.3,.4])
    assert guide.samples[0]['context']['followed_choice'] == branch
    assert guide.samples[0]['context']['actor_source'] == 'student'
    assert guide.trusted[0]


def test_outside_student_keeps_action_and_label_without_stale_execution():
    guide,view = setup()
    action = next(i for i,e in enumerate(intent_catalog()) if e['name']=='236B')*4
    actions=np.array([action]);guide.begin_decision(view,actions,np.zeros((1,3),np.float32))
    assert actions.tolist()==[action] and len(guide.samples)==1
    assert not guide.trusted[0] and guide.actors[0].runner is None
    assert guide.actors[0].reasons['STUDENT_CHOICE_OUTSIDE_SOURCE_NODE']==1


def test_offgrid_offer_invalidated_no_frozen_perception_or_old_label():
    guide,view=setup();actor=guide.actors[0]
    actor.resolve_node(actor.waiting_node['token'],'outside')
    actual=actor.initial_action
    row=actor.query(state(1),schema=SCHEMA,legal_actions=MASK,trusted_boundary=True,
                    receipt=ExecutionReceipt(0,actual,1,0,True,proof_version=2,
                                             sample_verified=True,sample_index=1))
    result=guide._admit(0,row,False)
    assert result['reason']=='OFFGRID_SOURCE_NODE' and actor.waiting_node is None
    assert actor.frame==1 and actor.memory[b'old_bt']==1
    assert not guide.samples and not guide.trusted[0]


def test_unreviewed_source_input_masked_not_neutral_target():
    guide,view=setup();actor=guide.actors[0]
    actor.resolve_node(actor.waiting_node['token'],'outside')
    actor.pending=dict(candidate=0,facing=1,done=False)
    result=guide._admit(0,actor.result(None,'UNREVIEWED'),True)
    assert result['reason']=='UNREVIEWED_SOURCE_OPERATION'
    assert result['training_label'] is None and actor.pending is None
    assert guide.samples==[]


def test_two_lanes_and_reset_are_isolated():
    guide,view=setup(2)
    first,second=guide.actors[0],guide.actors[1]
    first.resolve_node(first.waiting_node['token'],'outside')
    assert second.waiting_node is not None and second.serial==1
    guide.reset()
    assert not guide.actors and not guide.joins and not guide.advice


def test_stale_decision_observation_rejected():
    guide,view=setup();view.current[0]=state(4)
    with pytest.raises(ValueError,match='stale'):
        guide.begin_decision(view,np.array([0]),np.zeros((1,3),np.float32))


def test_actual_receipt_drives_each_subframe_without_replacing_action():
    guide,view=setup();actor=guide.actors[0]
    offer=guide.advice[0]['node_offer']
    action,_=command_for_branch(offer,'6A',guide.compiler)
    guide.begin_decision(view,np.array([action]),np.zeros((1,3),np.float32))
    submitted=actor.pending['candidate']
    class SyntheticJoin:
        def observe(self,frame,events,primitive,teacher,native):
            assert primitive==submitted and teacher is actor
            return ExecutionReceipt(frame-1,primitive,1,frame-1,True,proof_version=2,
                sample_verified=True,sample_index=frame),True,dict(intent_status='NOT_OBSERVED')
    guide.joins[0]=SyntheticJoin()
    view.last_primitive_actions=[submitted];view.supervision_boundary=False
    guide.observe(view,0,state(0),state(1),False,{})
    assert guide.counts['native_frames']==guide.counts['consumed_frames']==1
    assert actor.frame==1 and actor.memory[b'old_bt']==1
    assert guide.trusted[0] and actor.pending is not None
    assert guide.counts['accepted_frames']==0
    assert guide.report()['training_ready'] is False
