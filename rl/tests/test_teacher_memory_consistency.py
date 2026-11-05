"""Final bounded state contract, not original scheduler/DLL policy equivalence.

Packets and receipts here are SYNTHETIC. Real native rollout is a separate gate.
The reference executes original calculation but never a decision coroutine.
"""
from collections import Counter

import pytest
from lupa.lua51 import lua_type

from soku_rl.env.encoding import encode_action
from soku_rl.env.observation.shared_native import SCHEMA, assemble_shared, decode_shared
from soku_rl.policy.god.continuous import ExecutionReceipt
from test_teacher_continuous import teacher, MASK
from test_teacher_shared_native import native_example, public_example


def history_packet(frame, script):
    state = native_example(frame)
    state.world.update(weather=21, weather2=21, stage_number=12, bgm_number=0)
    # State changes exercise histories, defense counters, motion and object identity.
    actions = (0, 305, 505, 150, 220, 97, 200, 410)
    for seat, player in enumerate(state.players):
        player.update(char=(1 if script.startswith('01_') else 0)^seat,
            act=actions[(frame//8+seat)%len(actions)], frame=frame%8,
            y=float((frame%24)*3), yspeed=float(frame%7-3),
            x=320+seat*480+float(frame%19), xspeed=float(frame%5),
            dir=(1-2*seat)*(-1 if frame>=32 else 1),
            hitstop=int(frame%17==0), keys=(0,)*10,
            fflags=0, aflags=0)
        player['objects'][0].update(x=500+frame*2, frame=frame,
            xspeed=3.5+(frame%3), address=0x23456000+seat*256+(frame//16)*16)
    return assemble_shared(public_example(state),state,public_frame=frame)


def snapshot(actor):
    def value(item):
        if lua_type(item)=='table':
            return {key:value(v) for key,v in item.items() if lua_type(v)!='function' and not callable(v)}
        return item
    # The only main-owned historical exception in the audited shared calculation
    # is flag_kishitu; this Clear/no-card fixture keeps it at its observed value.
    return {key:value(v) for key,v in actor.memory.items()
            if lua_type(v)!='function' and not callable(v)
            and key not in (b'ex_combo',b'crush_combo',b'loop_count',b'math')
            and not key.startswith(b'_student')}


@pytest.mark.parametrize('script',['01_marisa_main.ai','00_reimu_main.ai'])
@pytest.mark.parametrize('cadence',[1,4])
def test_original_calculation_invariant_under_repeated_plan_loss(script,cadence,record_property):
    actor, reference = teacher(script), teacher(script)
    previous_facing=1
    checks=Counter()
    for frame in range(64):
        packet=history_packet(frame,script)
        native=decode_shared(packet,schema=SCHEMA)
        # Control RNG *inputs* to perception, since main also draws randomness.
        # This checks memory ownership, not equality of original thread schedules.
        reference.api.random_state=actor.api.random_state
        reference.api.observe(native)
        reference.mode(b'observation')
        if frame==0:
            reference.call(reference.env[b'teacher_initialize'])
        reference.call(reference.env[b'teacher_observe'])
        actual=actor.interface.action(encode_action(((-1 if frame%2 else 1),0,0,0,0,0,0,0)))
        receipt=None if frame==0 else ExecutionReceipt(frame-1,actual,previous_facing,frame-1,True,
                                                       interrupted=frame%19==0)
        result=actor.query(packet,schema=SCHEMA,receipt=receipt,
            trusted_boundary=frame%cadence==0,legal_actions=MASK)
        assert actor.fatal is None, result
        assert snapshot(actor)==snapshot(reference), (frame,script,cadence)
        assert actor.counts['observations']==frame+1
        if frame%cadence==0:
            actor.invalidate('TEST_STUDENT_CHOSE_UNRELATED_OPERATION')
            assert actor.runner is None and actor.pending is None
            assert not actor.tactics.pending
            assert snapshot(actor)==snapshot(reference)
            checks['discard_and_recover']+=1
        previous_facing=int(native.players[0]['dir'])
        checks['compared_frames']+=1
    assert checks['discard_and_recover']>=16
    assert actor.serial>1
    assert actor.counts['recoveries']>1
    assert actor.counts['accepted']==0  # no fabricated native action acceptance
    record_property('scope','synthetic state-invariance; equal perception RNG input; original calculation')
    record_property('compared_frames',checks['compared_frames'])
