"""Finite-helper DAgger targets remain teacher advice, never game overrides."""
import copy
import numpy as np
import pytest

from soku_rl.env.observation.shared_native import SCHEMA
from soku_rl.rl.source_dagger import SourceDAgger,finite_source_choice
from test_teacher_continuous import teacher,packet,install_decision,MASK
from test_node_dagger import setup


def prepared(code=b'key_reset();lvr623(ACT_B)'):
    template=teacher();guide=SourceDAgger(template.package,
        dict(script=template.script,instruction_limit=200000),template.interface,seed=17,max_bc_steps=0)
    _,view=setup();view.current=[packet(0)]
    actor=guide.create_actor(template.package,template.script,17,template.interface,
        initial_action=template.initial_action,allow_hitstop_replan=True,input_proof_version=2)
    guide.actors[0]=actor;guide.episodes[0]=1;guide.trusted[0]=False
    install_decision(actor,code)
    row=actor.query(packet(0),schema=SCHEMA,trusted_boundary=True,legal_actions=MASK)
    guide.advice[0]=guide._admit(0,row,True)
    return guide,view


@pytest.mark.parametrize('agree',[True,False])
def test_target_is_teacher_choice_even_on_student_disagreement(agree):
    guide,view=prepared();target=guide.advice[0]['finite_source_target']
    action=target if agree else (target+4)%620
    actions=np.array([action]);before=actions.copy()
    guide.begin_decision(view,actions,np.zeros((1,3),np.float32))
    assert np.array_equal(actions,before)
    assert len(guide.samples)==1 and guide.samples[0]['action']==target
    assert guide.trusted[0]==agree
    if not agree:assert guide.actors[0].pending is None
    assert guide.samples[0]['context']['actor_source']=='student'
    assert guide.samples[0]['context']['label_source']=='STUDENT_STATE_DAGGER'


@pytest.mark.parametrize('code',[
    b'key_reset();key_on(ACT_RIGHT);wait(2)',
    b'key_reset();key_on(ACT_B);wait(2)',
    b'key_reset();wait(2)',
    b'key_reset();lvr623h(ACT_B)',
])
def test_raw_hold_wait_and_charge_not_replaced_with_finite_or_neutral_target(code):
    guide,view=prepared(code)
    guide.begin_decision(view,np.array([0]),np.zeros((1,3),np.float32))
    assert not guide.samples and not guide.trusted[0]


def test_offgrid_source_has_no_target():
    guide,view=prepared();actor=guide.actors[0]
    row=copy.deepcopy(guide.advice[0]);row['frame']=1
    row['source_calls'][-1]['frame']=1
    row.pop('finite_source_target')
    result=guide._admit(0,row,False)
    assert 'finite_source_target' not in result and not guide.samples


def test_multiple_and_stale_operations_explicitly_rejected():
    guide,_=prepared();actor=guide.actors[0];row=copy.deepcopy(guide.advice[0])
    row['source_calls'].append(copy.deepcopy(row['source_calls'][-1]))
    assert finite_source_choice(row,actor,actor.catalog)==(None,'COMPOUND_SOURCE_OPERATIONS')
    row['source_calls'].pop();row['source_calls'][-1]['plan_id']+=1
    assert finite_source_choice(row,actor,actor.catalog)==(None,'STALE_SOURCE_OPERATION')


def test_restore_requires_source_contract_and_resets_live_plans():
    guide,_=prepared();saved=guide.save_state()
    guide.source_plans[0]=99
    guide.restore_state(saved)
    assert not guide.source_plans and not guide.actors
    del saved['finite_source_contract']
    with pytest.raises(ValueError,match='contract mismatch'):guide.restore_state(saved)
