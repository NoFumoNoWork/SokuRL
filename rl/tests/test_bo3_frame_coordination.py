"""Offline checks for independent decision boundaries and physical lane order."""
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


@pytest.mark.parametrize('terminal', [1, 2, 3, 4])
def test_only_terminal_lane_stops_and_next_match_waits_for_fresh_action(terminal):
    world = make_world((2, 3))
    rows = world.step.return_value
    calls = []
    def advance(slots, actions):
        calls.append((slots, actions))
        rows[2][2][AGENTS[0]] = len(calls) == terminal
        return rows

    world.step.side_effect = advance
    sync = Mock(return_value=1)
    raw = BO3Vec(world, slots=(2, 3), coordinate_decision=sync)
    view = FrameDecisionView(raw)
    _, rewards, dones, infos = view.step([1, 2])
    assert dones.tolist() == [True, False]
    assert rewards.tolist() == view.last_durations.tolist() == [terminal, 4]
    assert calls == [([2, 3], [1, 2])] * terminal + [([3], [2])] * (4 - terminal)
    assert [len(i['decision_frame_infos']) for i in infos] == [terminal, 4]
    assert [i['decision_frame_rewards'] for i in infos] == [[1.] * terminal, [1.] * 4]
    assert infos[0]['episode']['l'] == 17 and 'episode' not in infos[1]
    sync.assert_called_once_with((2,), (2,))
    world.reset_slots.assert_called_once_with([2])
    sync.return_value = 0
    _, _, dones, _ = view.step([0, 1])
    assert not dones.any() and calls[4:] == [([2, 3], [0, 1])] * 4
    assert view.native_frames.tolist() == [terminal + 4, 8]
    assert sync.call_args_list[-1] == call((), ())


def test_staggered_terminals_share_one_budget_even_when_every_lane_finishes_early():
    world = make_world((1, 3, 5))
    rows = world.step.return_value
    def advance(slots, actions):
        for slot in slots:
            rows[slot][2][AGENTS[0]] = world.step.call_count == {1: 3, 3: 1, 5: 2}[slot]
        return rows

    world.step.side_effect = advance
    budget = Mock(return_value=1)
    raw = BO3Vec(world, slots=(1, 3, 5), restart_budget=budget)
    _, rewards, dones, _ = FrameDecisionView(raw).step([1, 0, 2])
    assert rewards.tolist() == [3, 1, 2] and dones.all()
    assert world.step.call_count == 3
    budget.assert_called_once_with(3, 0, 3)
    world.reset_slots.assert_called_once_with([1])
    assert raw.retire == {3, 5}


def test_coordinate_finished_includes_quota_but_restart_candidates_exclude_it():
    slots = (1, 3, 5)
    world = make_world(slots, finished=slots)
    world.quotas[1] = 1
    sync = Mock(return_value=1)
    raw = BO3Vec(world, slots=slots, coordinate_decision=sync)
    _, _, done, _ = raw.step([0, 1, 2])
    sync.assert_called_once_with(slots, (3, 5))
    assert done.all() and raw.retire == {1, 5}
    world.reset_slots.assert_called_once_with([3])


@pytest.mark.parametrize('owner', ['role_goal', 'restart_budget'])
def test_coordinator_conflict_is_rejected_before_advancing(owner):
    world = make_world((4,))
    raw = BO3Vec(world, slots=(4,), **{owner: Mock()})
    raw.coordinate_decision = Mock()
    with pytest.raises(ValueError, match='exclusively'):
        raw.step([1])
    world.step.assert_not_called()


@pytest.mark.parametrize('allowed', [-1, 2])
def test_invalid_restart_grant_never_resets(allowed):
    world = make_world((5,), finished=(5,))
    raw = BO3Vec(world, slots=(5,), coordinate_decision=Mock(return_value=allowed))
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
