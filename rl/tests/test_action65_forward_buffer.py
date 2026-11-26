"""Decision-time input guard uses submitted directions, not requested action names."""
import pytest

from soku_rl.env.encoding import decode_action
from soku_rl.policy.action65 import INDEX
from soku_rl.rl.factual65_policy import Action65Controller

from test_command_panel import compiler


def state(frame, *, facing=1, segment=1, airborne=False):
    return dict(frame=frame, facing=facing, segment=segment, airborne=airborne,
                action=4, hitstop=0, frame_flags=0, character=1)


def tick(controller, frame, **kwargs):
    current = state(frame, **kwargs)
    del current['character']  # The formal per-frame state only carries this on selection.
    inputs = decode_action(controller.tick(current)).inputs
    controller.observe((), 0, current)
    return inputs


@pytest.mark.parametrize('direction', ('3move', '6move', '9move'))
def test_ground_236_starts_at_fixed_deadline_while_repeats_hold_down_back(direction):
    controller=Action65Controller(compiler(),forward_buffer_guard=True)
    controller.select(INDEX[direction],state(100))
    for frame in range(100,104):
        tick(controller, frame)
    controller.select(INDEX['236B'],state(104))
    pending = controller.pending_236
    inputs = {}
    for frame in range(104, 120):
        if frame in (108,112,116):
            assert not controller.attack_busy and controller.allows(INDEX['5A'],1)
            controller.select(INDEX['236B'], state(frame))
            assert controller.pending_236 is pending
        inputs[frame] = tick(controller, frame)
    assert all(inputs[f][:4] == (-1,1,0,0) for f in range(104,116))
    assert [inputs[f][:4] for f in range(116,120)] == [
        (0,1,0,0), (1,1,0,0), (1,0,0,1), (1,0,0,1)]
    assert controller.attempts[-1]['request_frame'] == 104
    assert controller.attempts[-1]['frame'] == 116


@pytest.mark.parametrize('replacement', ('5A', '6A', '9move', '2move', '5move'))
def test_other_action_replaces_waiting_236_on_its_decision_frame(replacement):
    controller=Action65Controller(compiler(),forward_buffer_guard=True)
    controller.select(INDEX['6move'],state(100))
    for frame in range(100,104):tick(controller, frame)
    controller.select(INDEX['236B'],state(104))
    for frame in range(104,108):tick(controller, frame)
    controller.select(INDEX[replacement], state(108))
    assert controller.pending_236 is None
    assert controller.attempts[-1]['command'] == replacement
    assert controller.attempts[-1]['frame'] == 108
    assert all(not tick(controller, frame)[3] for frame in range(108,125))


def test_no_ground_wait_for_airborne_or_no_recent_relative_forward():
    controller=Action65Controller(compiler(),forward_buffer_guard=True)
    controller.select(INDEX['6move'],state(100))
    for frame in range(100,104):controller.tick(state(frame))
    controller.select(INDEX['236B'],state(104,airborne=True))
    assert controller.execution.player.queue[0].direction==2

    controller.reset()
    controller.select(INDEX['236B'],state(200))
    assert controller.execution.player.queue[0].direction==2


@pytest.mark.parametrize('change', ({'facing': -1}, {'segment': 2}))
def test_pending_236_does_not_fire_after_facing_or_round_changes(change):
    controller=Action65Controller(compiler(),forward_buffer_guard=True)
    controller.select(INDEX['6move'],state(100))
    for frame in range(100,104):tick(controller, frame)
    controller.select(INDEX['236B'],state(104))
    assert tick(controller, 104)[:2] == (-1,1)
    assert not any(tick(controller,105,**change))
    assert controller.pending_236 is None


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
