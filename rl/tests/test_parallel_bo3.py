"""Contract of the centralized BO3 restart and decision coordinator."""
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from parallel_bo3 import ParallelBO3, Shard, decision_plan, learner_info, serve


def _training_args(*options):
    from train_target_card_bo3 import build_parser
    return build_parser().parse_args([
        "model", "bridge", "out", "--bridge-sha", "test", "--single-role", "MarisaGodToPassive",
        "--round-limit", "7200", "--passive-profile", "responsive_keepaway", *options])


@pytest.mark.parametrize("lanes", ["4", "6"])
def test_b2ppo_stage_is_part_of_resume_identity_and_profile_is_operational(lanes):
    from train_target_card_bo3 import cpu_execution_plan
    args = _training_args('--lane-count', lanes, '--sampler-workers', lanes, '--b2ppo-stage', '1')
    run, identity = cpu_execution_plan(args)
    assert run['algorithm'] == identity['algorithm'] == 'b2PPO'
    assert run['b2ppo_stage'] == identity['b2ppo_stage'] == 1
    assert len(identity['scheduler_sha256']) == 64
    args.profile_sampling = True
    assert cpu_execution_plan(args)[1] == identity
    args.b2ppo_stage = 2
    with pytest.raises(ValueError, match='frozen passive'):
        cpu_execution_plan(args)
    args.passive_corner_reference = 'teacher'
    run, identity = cpu_execution_plan(args)
    assert run['b2ppo_stage'] == identity['b2ppo_stage'] == 2
    assert len(identity['teacher_scheduler_sha256']) == 64
    args.sampler_workers = int(lanes) - 2
    with pytest.raises(ValueError, match='one sampler per lane'):
        cpu_execution_plan(args)


def test_reader_cli_keeps_default_resume_keys_and_records_opt_in(monkeypatch):
    from train_target_card_bo3 import cpu_execution_plan
    monkeypatch.delenv("SOKURL_COMPACT_OBSERVATION", raising=False)
    assert cpu_execution_plan(_training_args()) == (None, None)
    options = ("--lane-count", "4", "--sampler-workers", "4")
    normal, identity = cpu_execution_plan(_training_args(*options))
    assert set(identity) == {"sampler_workers", "learner_threads", "sampler_sha256", "learner_sha256"}
    assert not normal["split_seat_readers"] and normal["seat_reader_processes"] == 4
    assert normal["extra_reader_processes"] == 0
    run, inputs = cpu_execution_plan(_training_args(*options, "--split-seat-readers", "--max-cycles", "3"))
    for plan in (run, inputs):
        assert plan["sampler_workers"] == 4 and plan["split_seat_readers"] is True
        assert plan["seat_reader_processes"] == 8 and plan["extra_reader_processes"] == 4
    assert run["max_cycles"] == 3 and "max_cycles" not in inputs


def test_split_reader_rejects_compact_observations_before_launch(monkeypatch):
    from train_target_card_bo3 import run_owned
    monkeypatch.setenv("SOKURL_COMPACT_OBSERVATION", "64")
    with pytest.raises(ValueError, match="SOKURL_COMPACT_OBSERVATION=0"):
        run_owned(_training_args("--sampler-workers", "4", "--split-seat-readers"), None)


@pytest.mark.parametrize("options", [
    (), ("--sampler-workers", "2"), ("--lane-count", "6", "--sampler-workers", "4"),
    ("--sampler-workers", "4", "--single-role", "MarisaPassive"),
    ("--sampler-workers", "4", "--frozen"), ("--sampler-workers", "4", "--mask-passive-corner-hp"),
])
def test_split_reader_cli_rejects_unsupported_training_before_launch(options):
    from train_target_card_bo3 import run_owned
    with pytest.raises(ValueError, match="split-seat-readers|Parallel runs require"):
        run_owned(_training_args("--split-seat-readers", *options), None)


@pytest.mark.parametrize("enabled", [False, True])
def test_worker_overrides_inherited_reader_switch_before_game_setup(monkeypatch, tmp_path, enabled):
    import os
    import train_target_card_bo3 as trainer
    from parallel_bo3 import _worker
    monkeypatch.setenv("SOKURL_SPLIT_SEAT_READERS", "0" if enabled else "1")
    monkeypatch.setenv("SOKURL_GAME_DIR", str(tmp_path))

    def stop_at_setup(game):
        assert os.environ["SOKURL_SPLIT_SEAT_READERS"] == ("1" if enabled else "0")
        raise RuntimeError("stopped before game setup")

    monkeypatch.setattr(trainer, "configure_game", stop_at_setup)
    args = _training_args("--sampler-workers", "4", *(["--split-seat-readers"] if enabled else []))
    with pytest.raises(RuntimeError, match="stopped before game setup"):
        _worker(Mock(), [0], args, {}, 0, tmp_path, None)


def test_restart_budget_is_global_and_preserves_slot_order():
    admit = Mock(return_value=1)
    workers = [Shard([0, 2], None, None), Shard([3, 5], None, None)]
    assert decision_plan(workers, 25, [((0, 2), (2,)), ((5,), (5,))], admit) == ({0, 2, 5}, {2})
    admit.assert_called_once_with(28, 1, 2)


def test_quota_terminal_needs_no_restart_budget():
    admit = Mock()
    workers = [Shard([2], None, None), Shard([5], None, None)]
    assert decision_plan(workers, 0, [((), ()), ((5,), ())], admit) == ({5}, set())
    assert decision_plan(workers, 0, [((), ()), ((), ())], admit) == (set(), set())
    admit.assert_not_called()


@pytest.mark.parametrize('replies', [[((0, 0), ())], [((1,), ())], [((), (0,))],
                                     [((0, 2), (2, 0))], [((0,), (0, 0))]])
def test_restart_rejects_unknown_duplicate_or_unfinished_slots(replies):
    with pytest.raises(ValueError):
        decision_plan([Shard([0, 2], None, None)], 0, replies, Mock())


def _info(duration):
    return dict(decision_native_frames=duration, decision_frame_infos=[{} for _ in range(duration)],
                decision_frame_rewards=[1.] * duration)


def _parallel():
    world = SimpleNamespace(games=[{}], counts=[0] * 6, resets=[])
    obj = object.__new__(ParallelBO3)
    obj.num_envs = 4
    obj.venv = SimpleNamespace(venv=SimpleNamespace(frames=4))
    obj.raw = SimpleNamespace(world=world, retire=set(), slots=[0, 1, 3, 4])
    obj.gates = {s: SimpleNamespace() for s in obj.raw.slots}
    obj.passive = {}
    obj.pending = False
    obj.profile = False
    obj.control = SimpleNamespace(admit=Mock(return_value=1))
    obj.workers = []
    for slots in ([0, 1], [3, 4]):
        pipe = Mock()
        obj.workers.append(Shard(slots, None, pipe))
    return obj


def _packet(slots, durations, games, resets, retired):
    result = (np.array(slots)[:, None], np.array(durations, float),
              np.array([s in games for s in slots]), [_info(n) for n in durations])
    return (result, {s: (55, "left", s == 1) for s in slots}, [dict(index=1, lane_id=s) for s in games],
            [dict(slot=s) for s in resets], set(retired))


def test_one_barrier_preserves_independent_durations_order_gates_and_terminal_records():
    obj = _parallel()
    a, b = obj.workers
    a.pipe.recv.side_effect = [("decision", ((0, 1), (0, 1))),
                               ("result", _packet(a.slots, [3, 1], [1, 0], [0], [1]))]
    b.pipe.recv.side_effect = [("decision", ((4,), (4,))),
                               ("result", _packet(b.slots, [4, 2], [4], [], [4]))]
    obs, rewards, dones, infos = obj.step(np.arange(4))
    obj.control.admit.assert_called_once_with(4, 1, 3)
    for w, count in [(a, 1), (b, 0)]:
        assert w.pipe.recv.call_count == w.pipe.send.call_count == 2
        assert w.pipe.send.call_args == call(("continue", count))
    assert obs[:, 0].tolist() == [0, 1, 3, 4]
    assert rewards.tolist() == [3, 1, 4, 2]
    assert dones.tolist() == [True, True, False, True]
    assert [i["decision_native_frames"] for i in infos] == [3, 1, 4, 2]
    world = obj.raw.world
    assert [r["index"] for r in world.games[1:]] == [2, 3, 4]
    assert obj.passive == {0: False, 1: True, 3: False, 4: False}
    assert obj.gates[1].frame == 55 and obj.raw.retire == {1, 4}
    assert world.counts == [1, 1, 0, 0, 1, 0]
    assert world.resets == [dict(slot=0)]


def test_reset_then_uninterrupted_decision_preserves_all_lanes():
    obj = _parallel()
    for w in obj.workers:
        packet = _packet(w.slots, [4, 4], [], [], [])
        initial = ((packet[0][0], None, None, None), packet[1], [], [dict(slot=s) for s in w.slots], set())
        w.pipe.recv.side_effect = [("result", initial), ("decision", ((), ())), ("result", packet)]
    assert obj.reset()[:, 0].tolist() == obj.raw.slots
    _, rewards, dones, _ = obj.step(np.arange(4))
    assert not dones.any() and rewards.tolist() == [4.] * 4
    assert [row["slot"] for row in obj.raw.world.resets] == obj.raw.slots
    obj.control.admit.assert_not_called()


@pytest.mark.parametrize("bad", ["zero", "overrun", "short_live", "infos", "rewards", "games",
                                 "retire", "reset", "done"])
def test_bad_second_packet_does_not_apply_first_packet(bad):
    obj = _parallel()
    a, b = obj.workers
    a.pipe.recv.return_value = ("result", _packet(a.slots, [3, 1], [1, 0], [0], [1]))
    packet = _packet(b.slots, [4, 2], [4], [], [4])
    info = packet[0][3][1]
    if bad == "zero":
        info.update(_info(0))
    elif bad == "overrun":
        info.update(_info(5))
    elif bad == "short_live":
        packet[0][3][0].update(_info(2))
    elif bad in ("infos", "rewards"):
        info["decision_frame_" + bad].pop()
    elif bad == "games":
        packet[2].append(dict(lane_id=4))
    elif bad == "retire":
        packet[4].clear()
    elif bad == "reset":
        packet[3].append(dict(slot=4))
    elif bad == "done":
        packet[0][2][1] = False
    b.pipe.recv.return_value = ("result", packet)
    with pytest.raises(RuntimeError, match="[Ss]ampler"):
        obj._results(settlement=({0, 1, 4}, {0}))
    assert obj.raw.world.games == [{}] and not obj.raw.retire and not obj.passive


def test_worker_coordinates_only_at_decision_end():
    pipe = Mock()
    pipe.recv.side_effect = [("step", [7]), ("continue", 0), ("close", None)]
    raw = SimpleNamespace(slots=[2], world=SimpleNamespace(games=[], resets=[], reset_slots=Mock()),
                          retire=set())

    def step(actions):
        assert actions == [7]
        assert raw.coordinate_decision((), ()) == 0
        return [[2]], [4.], [False], [_info(4)]

    serve(pipe, SimpleNamespace(venv=SimpleNamespace(venv=raw), step=step), {}, None)
    assert [c.args[0][0] for c in pipe.send.call_args_list] == ["ready", "decision", "result"]


def test_shutdown_drains_pending_replies_before_close():
    pipe, process = Mock(), Mock()
    pipe.recv.side_effect = [("decision", ((), ())), ("result", None), ("closed", None)]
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
