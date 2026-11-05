"""Provenance cannot alter default source results or invent labels."""
import pytest
from soku_rl.policy.god.source_nodes import ObservedNodeTeacher
from soku_rl.env.observation.shared_native import SCHEMA
from soku_rl.policy.god.continuous import ExecutionReceipt
from test_node_following import make,state,drive
from test_teacher_continuous import MASK,packet,install_decision


def observed(seed=17):
    actor=make(seed=seed)
    return ObservedNodeTeacher(actor.package,actor.script,seed,actor.interface,
        initial_action=actor.initial_action,allow_hitstop_replan=True)


@pytest.mark.parametrize('seed',[0,1,2,17,99])
@pytest.mark.parametrize('node',['far_a','aaa'])
def test_observation_preserves_original_inputs_rng_and_plan(node,seed):
    base=make(seed=seed);actor=observed(seed)
    assert drive(base,node)==drive(actor,node)
    assert base.api.random_state==actor.api.random_state


def test_finite_helper_maps_from_source_not_output_keys():
    actor=observed();install_decision(actor,b'key_reset();lvr623(ACT_B)')
    row=actor.query(packet(0),schema=SCHEMA,trusted_boundary=True,legal_actions=MASK)
    calls=row['source_calls'];assert row['training_label'] is None
    assert calls[-1]['helper']=='lvr623' and calls[-1]['command']=='623B'
    assert calls[-1]['valid'] and calls[-1]['frame']==0
    assert calls[0]['choice'] is None
    nextrow=actor.query(packet(1),schema=SCHEMA,legal_actions=MASK,
        receipt=ExecutionReceipt(0,row['execution_label'],1,0,True))
    assert nextrow['source_calls']==[]  # held helper is not a fresh decision


def test_unknown_dependency_not_defaulted_even_after_a_finite_call():
    actor=observed();install_decision(actor,b'if enemy_cahr==9 then key_event(ACT_A) end')
    row=actor.query(packet(0),schema=SCHEMA,trusted_boundary=True,legal_actions=MASK)
    assert row['reason']=='UNTRUSTED_DECISION_DEPENDENCY'
    assert 'enemy_cahr' in row['detail'] and row['execution_label'] is None
    assert not any(c['valid'] for c in row['source_calls'])


def test_reset_and_raw_direction_are_not_finite_command_substitutes():
    actor=observed();install_decision(actor,b'key_reset();key_on(ACT_RIGHT);wait(2)')
    row=actor.query(packet(0),schema=SCHEMA,trusted_boundary=True,legal_actions=MASK)
    assert all(c['choice'] is None for c in row['source_calls'])
    assert row['training_label'] is None
