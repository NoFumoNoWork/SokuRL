"""Synthetic student-state routing, not native acceptance or training readiness."""
import copy
import pytest

from soku_rl.env.observation.shared_native import SCHEMA
from soku_rl.policy.god.command_intents import SourceCommandCompiler, intent_catalog
from soku_rl.rl.node_commands import command_for_branch, resolve_student_command
from test_node_following import make, state, drive
from test_teacher_continuous import MASK


def offered(node='far_a', seed=17):
    actor = make(seed=seed)
    row = actor.query(state(0, node), schema=SCHEMA, trusted_boundary=True, legal_actions=MASK)
    return actor, row['node_offer'], SourceCommandCompiler(actor.package)


@pytest.mark.parametrize('branch,name', [('6A','tap6A'), ('3A','tap3A'), ('5C','5C')])
def test_exact_program_and_unchanged_original_target(branch, name):
    actor, offer, compiler = offered('aaa' if branch == '5C' else 'far_a')
    snapshot = copy.deepcopy(offer)
    action, reason = command_for_branch(offer, branch, compiler)
    assert reason == 'EXACT_SOURCE_PROGRAM_DELAY_ZERO'
    assert intent_catalog()[action // 4]['name'] == name
    result = resolve_student_command(actor, offer, action, compiler)
    assert result['student_action'] == action and result['followed_choice'] == branch
    assert result['teacher_recommendation'] == snapshot['recommendation']
    assert result['plan_result']['training_label'] is None
    assert offer == snapshot
    assert result['native_verified'] is False


def test_alternative_student_does_not_replace_teacher_target():
    actor, offer, compiler = offered()
    original, _ = command_for_branch(offer, offer['recommendation'], compiler)
    alternative = '3A' if offer['recommendation'] == '6A' else '6A'
    action, _ = command_for_branch(offer, alternative, compiler)
    row = resolve_student_command(actor, offer, action, compiler)
    assert row['label_valid'] and row['teacher_action'] == original != action
    assert row['followed_choice'] == alternative
    assert actor.counts['invalidations'] == 0


@pytest.mark.parametrize('name,delay', [('6A',0), ('tap6A',1), ('236B',0)])
def test_outside_student_keeps_own_action_and_invalidates_only_plan(name, delay):
    actor, offer, compiler = offered()
    action = next(i for i,e in enumerate(intent_catalog()) if e['name'] == name)*4+delay
    row = resolve_student_command(actor, offer, action, compiler)
    assert row['student_action'] == action and row['followed_choice'] is None
    assert row['plan_result']['reason'] == 'STUDENT_CHOICE_OUTSIDE_SOURCE_NODE'
    assert actor.runner is None
    assert row['label_valid']  # disagreement is still a DAgger target


def test_wait_conditional_cannot_be_relabelled_as_immediate_attack():
    actor, offer, compiler = offered('aaa', seed=1)
    offer['recommendation'] = 'WAIT4_THEN_3A_OR_5A'
    assert command_for_branch(offer, offer['recommendation'], compiler) == (
        None, 'UNREPRESENTABLE_WAIT_AND_FEEDBACK')


@pytest.mark.parametrize('change,reason', [
    ({'frame':1}, 'OFFGRID_SOURCE_NODE'),
    ({'input_context':dict(hold_b=1, hold_c=0, requested=[0]*10)}, 'UNREVIEWED_HELD_INPUT_CONTEXT'),
])
def test_incomplete_timing_and_held_state_never_manufacture_label(change, reason):
    _, offer, compiler = offered()
    offer.update(change)
    assert command_for_branch(offer, '6A', compiler) == (None, reason)


def test_program_mismatch_not_approximation():
    _, offer, compiler = offered()
    offer['input_context']['front'] = offer['input_context']['down_front']
    assert command_for_branch(offer, '6A', compiler) == (None, 'SOURCE_PROGRAM_TIMING_MISMATCH')


@pytest.mark.parametrize('branch,node', [('6A','far_a'), ('3A','far_a'), ('5C','aaa')])
def test_full_main_outputs_match_entire_existing_command_recipe(branch, node):
    _, offer, compiler = offered(node)
    action, _ = command_for_branch(offer, branch, compiler)
    expected = compiler.canonical_frames(intent_catalog()[action // 4])
    rows = drive(make(), node, branch)
    actual = [r['keys'] for r in rows]
    # Compare all emitted frames, including release and completion, not just onset.
    assert tuple(actual[:len(expected)]) == expected


def test_mutated_offer_cannot_relabel_original_teacher():
    actor, offer, compiler = offered()
    offer['recommendation'] = '3A' if offer['recommendation'] == '6A' else '6A'
    with pytest.raises(ValueError, match='unaltered'):
        resolve_student_command(actor, offer, 0, compiler)


def test_failed_source_resolution_never_becomes_followed_branch_or_label(monkeypatch):
    actor,offer,compiler=offered()
    action,_=command_for_branch(offer,'6A',compiler)
    def broken(token,choice):
        actor.invalidate('TEST_DEPENDENCY_FAILURE')
        return actor.result(None,'UNTRUSTED_DECISION_DEPENDENCY')
    monkeypatch.setattr(actor,'resolve_node',broken)
    row=resolve_student_command(actor,offer,action,compiler)
    assert row['teacher_action'] is None and not row['label_valid']
    assert row['followed_choice'] is None and row['selected_branch']=='6A'
    assert row['label_reason']=='SOURCE_BRANCH_RESOLUTION_FAILED'


@pytest.mark.parametrize('branch', ['6A', '3A', '5C'])
def test_mirrored_synthetic_input_context_uses_same_relative_command(branch):
    _, offer, compiler = offered('aaa' if branch == '5C' else 'far_a')
    original, _ = command_for_branch(offer, branch, compiler)
    offer['input_context'].update(facing=-1, front=2, down_front=10)
    mirrored, reason = command_for_branch(offer, branch, compiler)
    assert mirrored == original and reason == 'EXACT_SOURCE_PROGRAM_DELAY_ZERO'


@pytest.mark.parametrize('action', [-1, 620, True, 0.0])
def test_invalid_student_contract_rejected(action):
    actor, offer, compiler = offered()
    with pytest.raises(ValueError):resolve_student_command(actor, offer, action, compiler)
