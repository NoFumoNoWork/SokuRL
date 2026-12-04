"""Contract of the centralized BO3 restart and decision coordinator."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from parallel_bo3 import ParallelBO3, Shard, frame_plan, learner_info


def test_restart_budget_is_global_and_preserves_slot_order():
    admit = Mock(return_value=1)
    assert frame_plan([0, 2, 3, 5], 25, [((0, 2), (2,)), ((5,), (5,))], admit) == (True, {2})
    admit.assert_called_once_with(28, 1, 2)


def test_quota_terminal_still_interrupts_remote_actions():
    admit = Mock()
    assert frame_plan([2, 5], 0, [((), ()), ((5,), ())], admit) == (True, set())
    assert frame_plan([2, 5], 0, [((), ()), ((), ())], admit) == (False, set())
    admit.assert_not_called()


@pytest.mark.parametrize('replies', [[((0,), ()), ((0,), ())], [((1,), ())], [((), (0,))]])
def test_restart_rejects_unknown_duplicate_or_unfinished_slots(replies):
    with pytest.raises(ValueError):
        frame_plan([0], 0, replies, Mock())


def test_decisions_preserve_order_gates_and_terminal_records():
    world = SimpleNamespace(games=[{}], counts=[0] * 6, resets=[])
    obj = object.__new__(ParallelBO3)
    obj.num_envs = 2
    obj.raw = SimpleNamespace(world=world, retire=set())
    obj.gates = {s: SimpleNamespace() for s in (1, 4)}
    obj.passive = {}
    obj.workers = []
    for slot in (1, 4):
        pipe = Mock()
        result = (np.array([[slot]]), np.array([1.]), np.array([True]), [dict(decision_native_frames=3)])
        pipe.recv.return_value = ("result", (result, {slot: (55, "left", slot == 1)},
                                              [dict(index=1, lane_id=slot)], [], {slot}))
        obj.workers.append(Shard([slot], None, pipe))
    with pytest.raises(RuntimeError, match="durations diverged"):
        obj._results(duration=4)
    assert world.games == [{}] and not obj.raw.retire and not obj.passive
    obs, rewards, dones, infos = obj._results(duration=3)
    assert obs[:, 0].tolist() == [1, 4]
    assert [r["index"] for r in world.games[1:]] == [2, 3]
    assert obj.passive == {1: True, 4: False}
    assert obj.gates[1].frame == 55 and obj.raw.retire == {1, 4}
    assert world.counts == [0, 1, 0, 0, 1, 0]


def test_shutdown_drains_pending_replies_before_close():
    pipe, process = Mock(), Mock()
    pipe.recv.side_effect = [("frame", ((), ())), ("result", None), ("closed", None)]
    process.is_alive.return_value = False
    process.exitcode = 0
    ParallelBO3._shutdown([Shard([3, 5], process, pipe)])
    pipe.send.assert_called_once_with(("close", None))
    assert pipe.recv.call_count == 3
    process.terminate.assert_not_called()
    process.join.assert_called_once()


def test_transport_keeps_credit_and_masks_without_duplicate_native_context():
    frame = dict(frame=16, native_combat_events=[dict(kind="ACTION_TRANSITION")],
                 bo3_reward=dict(pressure_chain=[]), target_cast_penalty=0.005)
    packed = learner_info(dict(decision_frame_infos=[dict(frame, shared_native_context=object())],
                               decision_native_frames=1, forced_input_continuation=True,
                               episode=dict(r=1., l=16), terminal_observation=[7]))
    assert packed["decision_frame_infos"] == [frame]
    assert packed["forced_input_continuation"] and packed["terminal_observation"] == [7]
    assert packed["episode"]["l"] == 16
