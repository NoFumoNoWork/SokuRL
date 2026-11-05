"""Synthetic consumer recovery; never proof of native move legality."""
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from soku_rl.env.encoding import decode_action, encode_action
from soku_rl.env.observation.shared_native import SCHEMA, decode_shared
from soku_rl.policy.god.continuous import ExecutionReceipt
from soku_rl.rl.source_dagger import SourceDAgger
from test_teacher_continuous import teacher, packet, install_decision, MASK


def guide(enabled=True):
    old = teacher()
    return SourceDAgger(old.package, dict(script=old.script, instruction_limit=200000),
                        old.interface, seed=17, max_bc_steps=0,
                        query_schedule='student_boundary', attack_requests=True,
                        fresh_query_recovery=enabled)


def receipt(frame, *, interrupted=True, sample=True, conflict=False, action=0, facing=1):
    return ExecutionReceipt(frame-1, action, facing, None, False, interrupted=interrupted,
                            proof_version=2, sample_verified=sample,
                            sample_index=frame if sample else None, scope_conflict=conflict)


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('sample,conflict', [(True, False), (False, False), (True, True)])
@pytest.mark.parametrize('boundary', [False, True])
@pytest.mark.parametrize('producer_boundary', [False, True])
def test_fresh_query_admission_keeps_input_and_actual_student_boundary_gates(enabled, sample, conflict, boundary, producer_boundary):
    g = guide(enabled)
    r = receipt(2, sample=sample, conflict=conflict)
    before = asdict(r)
    view = SimpleNamespace(supervision_boundary=boundary)
    native = decode_shared(packet(2), schema=SCHEMA)
    assert g.query_boundary_in_view(view, r, producer_boundary, native) == bool(enabled and sample and not conflict and boundary)
    assert asdict(r) == before  # The producer's interruption/acquisition facts are untouched.


def test_other_false_boundaries_and_dead_players_still_cannot_reenter():
    g = guide()
    view = SimpleNamespace(supervision_boundary=True)
    native = decode_shared(packet(4), schema=SCHEMA)
    r = receipt(4, interrupted=False)
    assert not g.query_boundary_in_view(view, r, False, native)
    native.players[0]['hp'] = 0
    assert not g.query_boundary_in_view(view, receipt(4), False, native)
    assert not g.query_boundary_in_view(view, receipt(4), True, native)


def test_interrupted_motion_is_discarded_then_restarted_at_student_boundary():
    g = guide()
    actor = g.create_actor(g.package, g.spec['script'], 17, g.interface,
                           initial_action=0, allow_hitstop_replan=True, input_proof_version=2)
    install_decision(actor, b'key_reset();lvr623(ACT_B)')
    initial = actor.query(packet(0), schema=SCHEMA, trusted_boundary=True, legal_actions=MASK)
    first_keys = decode_action(actor.interface.command(initial['execution_label'])).inputs
    assert actor.serial == 1 and actor.pending is not None
    for frame in range(1, 5):
        r = receipt(frame)
        native = decode_shared(packet(frame), schema=SCHEMA)
        view = SimpleNamespace(supervision_boundary=frame == 4)
        boundary = g.query_boundary_in_view(view, r, False, native)
        row = actor.query(packet(frame), schema=SCHEMA, receipt=r,
                          trusted_boundary=boundary, legal_actions=MASK)
        assert actor.memory[b'old_bt'] == frame
        if frame < 4:
            assert row['reason'] == 'WAIT_TRUSTED_BOUNDARY'
            assert actor.runner is None and actor.pending is None
    assert actor.serial == 2
    assert actor.reasons['NATIVE_INTERRUPT'] == 1
    assert actor.counts['recoveries'] == 1
    assert decode_action(actor.interface.command(row['execution_label'])).inputs == first_keys
    assert actor.counts['accepted'] == 0


def test_repeated_rejection_retains_observation_memory_and_real_input_not_old_suggestion():
    g = guide()
    actor = g.create_actor(g.package, g.spec['script'], 17, g.interface,
                           initial_action=0, allow_hitstop_replan=True, input_proof_version=2)
    install_decision(actor, b'key_on(ACT_B);wait(6)')
    actor.query(packet(0), schema=SCHEMA, trusted_boundary=True, legal_actions=MASK)
    actual = g.interface.action(encode_action((-1, 0, 0, 0, 0, 0, 0, 0)))
    for frame in range(1, 13):
        r = receipt(frame, action=actual)
        view = SimpleNamespace(supervision_boundary=frame % 4 == 0)
        native = decode_shared(packet(frame), schema=SCHEMA)
        row = actor.query(packet(frame), schema=SCHEMA, receipt=r,
                          trusted_boundary=g.query_boundary_in_view(view, r, False, native), legal_actions=MASK)
        assert actor.memory[b'old_bt'] == frame
        if frame % 4 == 0:
            keys = decode_action(actor.interface.command(row['execution_label'])).inputs
            assert keys[:2] == (-1, 0) and keys[3] == 1
    assert actor.serial == 4 and actor.counts['recoveries'] == 3
    assert actor.counts['observations'] == 13 and actor.counts['accepted'] == 0
    assert actual == r.action and not g.samples  # No fabricated labels or control override.


def test_recovery_contract_restore_and_legacy_compatibility():
    enabled = guide()
    state = enabled.save_state()
    guide().restore_state(state)
    with pytest.raises(ValueError, match='recovery contract'):
        guide(False).restore_state(state)
    legacy = guide(False).save_state()
    legacy.pop('fresh_query_recovery')
    legacy.pop('fresh_query_recovery_contract')
    guide(False).restore_state(legacy)
    with pytest.raises(ValueError, match='recovery contract'):
        guide().restore_state(legacy)
    assert enabled.report()['fresh_query_recovery_contract'] == 1


def test_recovery_requires_actual_student_boundary_contract():
    old = teacher()
    with pytest.raises(ValueError, match='student-boundary'):
        SourceDAgger(old.package, dict(script=old.script, instruction_limit=200000), old.interface,
                     query_schedule='student_boundary', fresh_query_recovery=True)


def test_reset_does_not_carry_old_teacher_plans():
    g = guide()
    old = g.create_actor(g.package, g.spec['script'], 17, g.interface,
                         initial_action=0, allow_hitstop_replan=True, input_proof_version=2)
    other = g.create_actor(g.package, g.spec['script'], 18, g.interface,
                           initial_action=0, allow_hitstop_replan=True, input_proof_version=2)
    assert old.lua is not other.lua and old.memory is not other.memory
    g.actors[0] = old
    g.actors[1] = other
    g.source_plans[0] = 99
    g.reset()
    assert not g.actors and not g.source_plans and g.fresh_query_recovery
