"""Command-v2 contracts, source fidelity and independent restoration tests."""
import numpy as np
import pytest
import torch
from sokurl_platform.command_input import CommandPlayer
from soku_rl.policy.god.command_intents import MOTIONS, intent_catalog
from soku_rl.rl.intent_commands import IntentController, teacher_choice
from soku_rl.rl.takeover_training import Demonstrations
from test_command_intents import adapted
from test_teacher_continuous import teacher, packet, install_decision, MASK


@pytest.mark.parametrize('motion',MOTIONS)
@pytest.mark.parametrize('facing',[1,-1])
def test_charged_helper_matches_prefix_then_holds_until_explicit_release(motion,facing):
    actor=adapted()
    entry=next(e for e in intent_catalog() if e['name']==motion+'holdB')
    frames=actor.compiler.canonical_frames(entry,facing)
    player=CommandPlayer(actor.compiler.program(entry))
    assert [player.next(t,facing) for t in range(len(frames))]==list(frames)
    assert [player.next(t,facing) for t in range(len(frames),len(frames)+8)]==[frames[-1]]*8
    assert not player.done
    state=dict(frame=0,facing=facing,action=0,hitstop=0,frame_flags=0,segment=0)
    controller=IntentController(actor.compiler)
    controller.select(actor.by_name[entry['name']],state)
    controller.tick(state)
    controller.select(actor.by_name['RELEASE'],state|dict(frame=1))
    assert controller.active is None


def test_known_nil_is_original_lua_nil_not_enemy_character_or_general_default():
    actor=adapted()
    install_decision(actor,b'if enemy_cahr==nil then key_event(ACT_B) else key_event(ACT_C) end')
    result=actor.query(packet(0),schema='shared_current_native_v1',trusted_boundary=True,legal_actions=MASK)
    assert any(e['valid'] and e['command']=='5B' for e in result['command_intents'])
    strict=teacher()
    install_decision(strict,b'if enemy_cahr==nil then key_event(ACT_B) end')
    row=strict.query(packet(0),schema='shared_current_native_v1',trusted_boundary=True,legal_actions=MASK)
    assert row['training_label'] is None
    install_decision(actor,b'if totally_unknown_field==nil then key_event(ACT_B) end')
    row=actor.query(packet(1),schema='shared_current_native_v1',trusted_boundary=True,legal_actions=MASK)
    assert row['training_label'] is None


def test_command_demonstrations_accept_new_vocab_and_reject_outside():
    buffer=Demonstrations(3,10000,action_count=len(intent_catalog()))
    assert buffer.add(np.zeros(8,np.float32),95,actor_source='teacher',valid=True,context={'schema':'v2'})
    with pytest.raises(ValueError):
        buffer.add(np.zeros(8,np.float32),len(intent_catalog()),actor_source='teacher',valid=True,context={})
    assert not buffer.add(np.zeros(8,np.float32),3,actor_source='student',valid=True,context={})


@pytest.mark.parametrize('direction', [1,2,3,4,6,7,8,9])
@pytest.mark.parametrize('facing',[1,-1])
def test_two_key_jump_flight_timing_matches_original_helper(direction,facing):
    actor=adapted()
    entry=actor.catalog[actor.by_name[f'tap{direction}D']]
    frames=actor.compiler.canonical_frames(entry,facing)
    player=CommandPlayer(actor.compiler.program(entry))
    assert [player.next(t,facing) for t in range(len(frames))]==list(frames)


def test_source_hold_continuation_requires_actual_matching_held_keys():
    actor=adapted()
    actor.query(packet(0),schema='shared_current_native_v1',trusted_boundary=True,legal_actions=MASK)
    controller=IntentController(actor.compiler)
    state=dict(frame=0,facing=1,action=0,hitstop=0,frame_flags=0,segment=0)
    controller.select(actor.by_name['236holdB'],state)
    controller.teacher_plan_trusted=True
    from soku_rl.env.encoding import encode_action
    held=actor.interface.action(encode_action((0,0,0,1,0,0,0,0)))
    neutral=actor.interface.action(encode_action((0,)*8))
    assert teacher_choice({'training_label':held},actor,controller)[1]
    assert teacher_choice({'training_label':neutral},actor,controller)[0]!=actor.by_name['CONTINUE']


@pytest.mark.parametrize('button',['A','B','C'])
@pytest.mark.parametrize('facing',[1,-1])
def test_dash_attack_dual_button_source_and_executor(button,facing):
    actor=adapted()
    entry=actor.catalog[actor.by_name[f'tap5D{button}']]
    frames=actor.compiler.canonical_frames(entry,facing)
    player=CommandPlayer(actor.compiler.program(entry))
    assert [player.next(t,facing) for t in range(len(frames))]==list(frames)
    install_decision(actor,b'key_reset();key_event2(ACT_D,ACT_'+button.encode()+b')')
    result=actor.query(packet(0,facing=facing),schema='shared_current_native_v1',trusted_boundary=True,legal_actions=MASK)
    assert any(e['valid'] and e['command']==f'tap5D{button}' for e in result['command_intents'])
