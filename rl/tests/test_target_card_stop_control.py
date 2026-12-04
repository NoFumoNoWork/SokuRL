from types import SimpleNamespace

import numpy as np
import pytest

from soku_rl.env.encoding import AGENTS
from soku_rl.rl.bo3_training_env import BO3Vec, RoleMatchGoal
import train_target_card_bo3 as trainer
from train_target_card_bo3 import StopControl, phase_quotas


@pytest.mark.parametrize(("target", "restarted"), [(60, {0, 1}), (59, {0}), (57, set())])
def test_parallel_terminals_reserve_active_bo3s_before_reset(tmp_path, target, restarted):
    report = {}
    control = StopControl(tmp_path, report)
    control.path.write_text(f'{{"stop_at": {target}}}', encoding="utf-8")
    vec = BO3Vec.__new__(BO3Vec)
    vec.num_envs = 4
    vec._finished = set()
    vec.coordinate_decision = None
    vec.restart_budget = control.admit
    vec.role_goal = None
    vec.retire, vec.slots, vec.pending = set(), list(range(4)), np.zeros(4)
    vec.stack = lambda: None
    vec.update_reset_infos = lambda: None
    player = AGENTS[0]
    obs = {player: np.zeros(1)}
    info = dict(episode=0, bo3_return=1, frame=1, hp=(1, 0), outcome="p1_win",
                bo3={"scores": (2, 0)}, bo3_rounds=[], signed_net_hp_total=1, bo3_damage={})
    vec.world = SimpleNamespace(
        step=lambda slots, _: {slot: (obs, {player: 0}, {player: slot < 2}, {player: False}, {player: info})
                               for slot in slots},
        lanes=[("MarisaGod", 0)] * 4, context={0: {}, 1: {}}, card_counts={}, actors={0: None, 1: None},
        games=[None] * 54, game_offset=0, phase=0, counts=[13, 13, 14, 14], quotas=[25] * 4,
        reset_slots=lambda slots: assert_reset(slots, restarted),
    )
    vec.step_wait()
    assert len(vec.world.games) == 56
    assert vec.retire == {0, 1} - restarted
    assert 56 + 2 + len(restarted) == max(target, 58)


def assert_reset(slots, expected):
    assert set(slots) == expected


def test_passive_match_goal_preserves_both_god_lanes_and_caps_only_passive():
    lanes = [("MarisaPassive", 0), ("MarisaPassive", 1)] * 2 + [("MarisaGod", 0), ("MarisaGod", 1)]
    goal = RoleMatchGoal(lanes, "MarisaPassive", 120)
    assert goal.admit([0]*6, (), range(6)) == list(range(6))
    counts = [47, 24, 24, 24, 84, 88]
    assert goal.admit(counts, (), range(6)) == [0, 4, 5]
    assert goal.admit(counts, (0, 5), (1, 2, 3, 4)) == [4]
    assert not goal.reached(counts)
    assert goal.reached([48, 24, 24, 24, 84, 88])


@pytest.mark.parametrize("final", (False, True))
def test_passive_stop_reserves_inflight_without_capping_god_restarts(final):
    vec = BO3Vec.__new__(BO3Vec)
    vec.num_envs = 4
    vec._finished = set()
    vec.coordinate_decision = None
    vec.restart_budget = None
    lanes = [("MarisaPassive", 0)] * 4 + [("MarisaGod", 0)] * 2
    vec.role_goal = RoleMatchGoal(lanes, "MarisaPassive", 120)
    vec.retire, vec.slots = set(), [0, 1, 4, 5]
    vec.pending = np.zeros(len(vec.slots))
    vec.stack = lambda: None
    vec.update_reset_infos = lambda: None
    player = AGENTS[0]
    obs = {player: np.zeros(1)}
    info = dict(episode=0, bo3_return=1, frame=1, hp=(1, 0), outcome="p1_win",
                bo3={"scores": (2, 0)}, bo3_rounds=[], signed_net_hp_total=1, bo3_damage={})
    finished = {0, 1, 4} if final else {0, 4}
    resets = []
    vec.world = SimpleNamespace(
        step=lambda slots, _: {slot: (obs, {player: 0}, {player: slot in finished}, {player: False},
                                      {player: info}) for slot in slots},
        lanes=lanes, context=dict.fromkeys(finished, {}), card_counts={},
        actors=dict.fromkeys(finished), games=[], game_offset=0, phase=0,
        counts=[47, 23, 24, 24, 84, 88], quotas=[None]*6, reset_slots=resets.extend,
    )
    vec.step_wait()
    assert {row['lane_id'] for row in vec.world.games} == finished
    assert resets == ([] if final else [4])
    assert vec.retire == (set(vec.slots) if final else {0})
    assert sum(vec.world.counts[:4]) == (120 if final else 119)


def test_stop_request_revisions_are_accepted_until_drain(tmp_path):
    report = {}
    control = StopControl(tmp_path, report)
    assert control.admit(50, 3, 1) == 1
    control.path.write_text('{"stop_at": 60}', encoding="utf-8")
    assert control.admit(54, 3, 1) == 1
    control.path.write_text('{"stop_at": true}', encoding="utf-8")
    assert control.admit(55, 3, 1) == 1
    assert "stop_control_error" in report
    control.path.write_text('{"stop_at": 59}', encoding="utf-8")
    assert control.admit(56, 3, 1) == 0
    assert "stop_control_error" not in report
    control.path.write_text('{"stop_at": null}', encoding="utf-8")
    assert control.admit(57, 2, 1) == 0
    assert report["external_stop_floor"] == report["external_stop_at"] == 59


def test_resume_assigns_exactly_the_remaining_three_matches():
    counts = [14, 14, 15, 14]
    assert phase_quotas(counts, 60) == [15, 15, 15, 15]


def test_longer_safety_horizon_keeps_native_observation_time_scale():
    episode = SimpleNamespace(backend_observation=lambda: {"mode": "animation", "max_frames": 100_000})
    assert trainer.slot_observation_config(episode) == {"mode": "animation", "max_frames": 50_000}


def test_single_world_seed_override_survives_resume_and_rejects_completed_game():
    games = [{"phase": 2, "lane_id": 1, "context": {"match_ordinal": 0}}]
    result = trainer.world_seed_overrides([], (2, 0, 0, 123), trainer.EXPANDED_PHASES, games)
    assert result == [(2, 0, 0, 123)]
    assert trainer.world_seed_overrides(result, None, trainer.EXPANDED_PHASES, games) == result
    with pytest.raises(ValueError, match="completed match"):
        trainer.world_seed_overrides(result, (2, 1, 0, 123), trainer.EXPANDED_PHASES, games)


def test_expanded_curriculum_fills_600_and_preserves_the_first_200():
    prefix = [dict(phase=phase, lane_id=lane, role=role)
              for phase, (role, budget) in enumerate(trainer.DEFAULT_PHASES[:2])
              for lane in range(4) for _ in range(budget // 4)]
    trainer.validate_curriculum(prefix, trainer.EXPANDED_PHASES)
    assert [budget for _, budget in trainer.EXPANDED_PHASES] == [100, 100, 120, 40, 40, 120, 40, 40]
    assert phase_quotas({}, budget=120) == [30] * 4
    assert phase_quotas({}, budget=40) == [10] * 4
    with pytest.raises(ValueError, match="selected curriculum"):
        trainer.validate_curriculum(prefix + [dict(phase=2, lane_id=0, role="MarisaGod")],
                                    trainer.EXPANDED_PHASES)


def test_expanded_matchups_keep_student_marisa_on_both_seats():
    episode = SimpleNamespace(backend_observation=lambda: {"match": {}})
    lanes = [("YoumuGod", 0), ("YoumuGod", 1), ("CirnoGod", 0), ("CirnoGod", 1)]
    matches = trainer.slot_matchups(episode, lanes)
    assert [[match[f"player_{seat}"]["character"] for seat in range(2)] for match in matches.values()] == [
        [1, 5], [5, 1], [1, 16], [16, 1]]


def test_two_remaining_phases_reuse_one_owned_private_game(monkeypatch, tmp_path):
    report = {"games": [{"phase": phase} for phase in range(4) for _ in range(100)]}
    args = SimpleNamespace(stop_at=None, output=tmp_path)
    game = tmp_path / "game"
    game.mkdir()
    calls = []
    monkeypatch.setattr(trainer, "reopen_private_game", lambda *args: calls.append("reopen"))
    monkeypatch.setattr(trainer, "configure_game", lambda *args: calls.append("configure"))

    def stage(model, args, report, phase, *rest):
        calls.append((phase, model))
        report["games"].extend([{"phase": phase}] * 100)
        return "continued", False

    monkeypatch.setattr(trainer, "stage", stage)
    assert not trainer.run_stages("checkpoint", args, report, None, None, None, game, None)
    assert calls == ["reopen", "configure", (4, "checkpoint"), (5, "continued")]
    assert len(report["games"]) == 600
