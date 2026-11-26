"""Decision-time input guard uses submitted directions, not requested action names."""
import pytest

from soku_rl.env.encoding import decode_action
from soku_rl.policy.action65 import INDEX
from soku_rl.rl.factual65_policy import Action65Controller

from test_command_panel import compiler


def state(frame, *, facing=1, segment=1, airborne=False):
    return dict(frame=frame, facing=facing, segment=segment, airborne=airborne,
                action=4, hitstop=0, frame_flags=0, character=1)


@pytest.mark.parametrize('direction', ('3move', '6move', '9move'))
def test_ground_forward_component_waits_only_until_old_input_is_over_12_frames(direction):
    controller=Action65Controller(compiler(),forward_buffer_guard=True,forward_buffer_gap=13)
    controller.select(INDEX[direction],state(100))
    for frame in range(100,104):
        controller.tick(state(frame))
    controller.select(INDEX['236B'],state(104))
    assert controller.execution.player.queue[0].direction==5
    assert controller.execution.player.queue[0].frames==10
    buttons=[]
    for frame in range(104,118):
        keys=decode_action(controller.tick(state(frame))).inputs
        if keys[3]:buttons.append(frame)
    assert buttons==[116,117]
    assert buttons[0]-103==13


def test_default_guard_waits_for_verified_15_frame_gap():
    controller=Action65Controller(compiler(),forward_buffer_guard=True)
    controller.select(INDEX['6move'],state(100))
    for frame in range(100,104):controller.tick(state(frame))
    controller.select(INDEX['236B'],state(104))
    assert controller.execution.player.queue[0].frames==12
    button=next(frame for frame in range(104,120)
                if decode_action(controller.tick(state(frame))).inputs[3])
    assert button-103==15


def test_no_ground_wait_for_airborne_or_no_recent_relative_forward():
    controller=Action65Controller(compiler(),forward_buffer_guard=True)
    controller.select(INDEX['6move'],state(100))
    for frame in range(100,104):controller.tick(state(frame))
    controller.select(INDEX['236B'],state(104,airborne=True))
    assert controller.execution.player.queue[0].direction==2

    controller.reset()
    controller.select(INDEX['236B'],state(200))
    assert controller.execution.player.queue[0].direction==2


def test_facing_and_segment_are_scoped_and_default_program_is_unchanged():
    controller=Action65Controller(compiler(),forward_buffer_guard=True)
    controller.select(INDEX['6move'],state(100))
    for frame in range(100,104):controller.tick(state(frame))
    controller.select(INDEX['236B'],state(104,facing=-1))
    assert controller.execution.player.queue[0].direction==2
    controller.reset()
    controller.select(INDEX['6move'],state(100))
    for frame in range(100,104):controller.tick(state(frame))
    controller.select(INDEX['236B'],state(104,segment=2))
    assert controller.execution.player.queue[0].direction==2
    default=Action65Controller(compiler())
    default.select(INDEX['236B'],state(104))
    assert default.execution.player.queue[0].direction==2
