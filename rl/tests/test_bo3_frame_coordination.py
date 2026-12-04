"""Offline checks for synchronized decision boundaries and physical lane order."""
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
from gymnasium import spaces

from soku_rl.env.encoding import AGENTS
from soku_rl.rl.bo3_training_env import BO3Vec, retire_view
from soku_rl.rl.frame_decisions import FrameDecisionView


def make_world(slots, finished=()):
    student = AGENTS[0]
    interface = SimpleNamespace(observation_space=spaces.Box(0, 100, (1,), np.float32),
                                action_space=spaces.Discrete(3))
    observations = {s: {student: np.asarray([s], np.float32)} for s in slots}
    details = dict(episode='current', frame=17, bo3_return=1., hp=(10000, 0), outcome='win',
                   bo3={'scores': (2, 0)}, bo3_rounds=[], signed_net_hp_total=10000, bo3_damage={})
    rows = {s: (observations[s], {student: 1.}, {student: s in finished},
                {student: False}, {student: details}) for s in slots}
    return SimpleNamespace(interface=interface, step=Mock(return_value=rows),
                           reset_slots=Mock(), observations=observations,
                           infos={s: {student: {}} for s in slots}, actors=dict.fromkeys(slots),
                           lanes=[('MarisaGod', 0)] * 6, context={s: {} for s in slots},
                           game_offset=0, games=[], phase=0, card_counts={}, counts=[0] * 6,
                           quotas=[2] * 6)


def test_remote_terminal_shortens_only_the_current_decision():
    world = make_world((2, 3))
    sync = Mock(side_effect=[(False, 0), (True, 0)] + [(False, 0)] * 4)
    raw = BO3Vec(world, slots=(2, 3), coordinate_frame=sync)
    view = FrameDecisionView(raw)
    for duration in (2, 4):
        _, rewards, dones, infos = view.step([1, 2])
        assert not dones.any() and rewards.tolist() == [duration, duration]
        assert all(info['decision_native_frames'] == len(info['decision_frame_infos']) == duration
                   for info in infos)
    assert sync.call_args_list == [call((), ())] * 6
    world.reset_slots.assert_not_called()


def test_decision_repeat_accepts_an_environment_without_global_done():
    raw = BO3Vec(make_world((0,)), slots=(0,))
    del raw.global_done
    raw.step = Mock(return_value=(np.zeros((1, 1)), np.ones(1), np.zeros(1, bool), [{}]))
    _, rewards, _, infos = FrameDecisionView(raw).step([1])
    assert rewards.tolist() == [4] and infos[0]['decision_native_frames'] == 4


def test_coordinate_finished_includes_quota_but_restart_candidates_exclude_it():
    slots = (1, 3, 5)
    world = make_world(slots, finished=slots)
    world.quotas[1] = 1
    sync = Mock(return_value=(True, 1))
    raw = BO3Vec(world, slots=slots, coordinate_frame=sync)
    _, _, done, _ = raw.step([0, 1, 2])
    sync.assert_called_once_with(slots, (3, 5))
    assert done.all() and raw.retire == {1, 5}
    world.reset_slots.assert_called_once_with([3])


@pytest.mark.parametrize('owner', ['role_goal', 'restart_budget'])
def test_coordinator_conflict_is_rejected_before_advancing(owner):
    world = make_world((4,))
    raw = BO3Vec(world, slots=(4,), **{owner: Mock()})
    raw.coordinate_frame = Mock()
    with pytest.raises(ValueError, match='exclusively'):
        raw.step([1])
    world.step.assert_not_called()


@pytest.mark.parametrize('allowed', [-1, 2])
def test_invalid_restart_grant_never_resets(allowed):
    world = make_world((5,), finished=(5,))
    raw = BO3Vec(world, slots=(5,), coordinate_frame=Mock(return_value=(True, allowed)))
    with pytest.raises(ValueError, match='restart count'):
        raw.step([1])
    world.reset_slots.assert_not_called()


@pytest.mark.parametrize('already_sliced', [False, True])
def test_compaction_preserves_card_and_attack_state_by_physical_slot(already_sliced):
    batch = SimpleNamespace(_close_slots=Mock())
    raw = SimpleNamespace(slots=[2, 5], retire={2}, world=SimpleNamespace(batch=batch), reset_infos=[2, 5])
    cards = [5] if already_sliced else [2, 5]
    base = SimpleNamespace(venv=raw, reset_infos=[2, 5], controllers=[2, 5], builders=[2, 5],
                           attack_entry_ledgers=[2, 5], current=[2, 5], preparations=cards,
                           episode_costs=np.array(cards), policy_observations=np.array([[2], [5]]),
                           last_durations=np.array([4, 4]), native_frames=np.array([22, 55]),
                           terminal_context={})
    view = SimpleNamespace(venv=base, reset_infos=[2, 5], rings=[2, 5], terminals={})
    assert retire_view(view) == [1]
    batch._close_slots.assert_called_once_with({2})
    assert raw.slots == base.attack_entry_ledgers == base.preparations == base.episode_costs.tolist() == [5]
    assert view.rings == [5] and base.native_frames.tolist() == [55]
    raw.retire.add(5)
    assert retire_view(view) == []
    batch._close_slots.assert_called_with({5})
