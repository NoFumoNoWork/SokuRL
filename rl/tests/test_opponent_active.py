"""Offline checks for independent decision lengths in the matchup view."""
from unittest.mock import Mock

import numpy as np
import pytest

from soku_rl.policy.population import UniformPolicy
from soku_rl.rl.frame_decisions import FrameDecisionView
from soku_rl.rl.matchup_env import MatchupMixtureVecEnv
from test_matchup_response import SeatGame


class StaggeredGame(SeatGame):
    num_envs = 2

    def __init__(self):
        self.resets = []
        self.steps = []

    def reset_matchups(self, seeds, matches):
        self.resets.append(tuple(seeds))
        return super().reset_matchups(seeds, matches)

    def step(self, actions):
        self.steps.append(tuple(actions))
        obs, rewards, terms, truncs, infos = super().step(actions)
        if 1 in actions:
            terms[1] = dict.fromkeys(terms[1], False)
            truncs[1] = dict.fromkeys(truncs[1], len(self.steps) == 3)
        return obs, rewards, terms, truncs, infos


def make_view():
    setup = {"character": 1, "palette": 0, "deck": 0}
    return MatchupMixtureVecEnv(StaggeredGame(), "balanced", [UniformPolicy("test", 4)],
                                [1.], 123, setup, [setup])


@pytest.mark.parametrize("auto_reset", [True, False])
def test_inactive_lane_preserves_observation_actor_and_accounting(auto_reset):
    view = make_view()
    view.auto_reset = auto_reset
    view.reset()
    actions = np.array([2, 3])
    obs, _, done, infos = view.step_active(actions, (0, 1), last=False)
    assert done.tolist() == [True, False]
    assert infos[0]["terminal_observation"].tolist() == [-1]
    assert obs[0].tolist() == ([0] if auto_reset else [-1])
    actor = view.actors[0] = Mock()
    previous = view.episode_context[0]
    next_obs, rewards, done, infos = view.step_active(actions, (1,), last=False)
    assert np.array_equal(next_obs[0], obs[0])
    assert rewards.tolist() == [0., -1.] and not done.any() and infos[0] == {}
    assert view.env.actions[1]["player_1"] == 3
    assert view.lengths.tolist() == ([0, 2] if auto_reset else [1, 2])
    assert view.returns.tolist() == view.base_returns.tolist() == ([0., -2.] if auto_reset else [1., -2.])
    _, _, done, infos = view.step_active(actions, (1,), last=True)
    assert done.tolist() == [False, True] and infos[1]["source_truncated"]
    assert infos[1]["episode"] == {"r": -3., "l": 3}
    assert infos[1]["training_context"]["base_return"] == -3.
    assert view.episode_context[0] is previous and view.actors[0] is actor
    actor.act.assert_not_called()
    assert view.env.resets == ([(0, 1), (0,), (1,)] if auto_reset else [(0, 1)])
    if not auto_reset:
        with pytest.raises(RuntimeError, match="explicit reset"):
            view.step_active(actions, (0,), last=True)
        view.reset()
        assert not view.terminal_pending


def test_frame_repeat_stops_each_lane_at_its_own_terminal():
    raw = make_view()
    view = FrameDecisionView(raw, frames=4)
    initial = view.reset()
    obs, rewards, done, infos = view.step([2, 3])
    assert raw.env.steps == [(0, 1), (1,), (1,)]
    assert raw.env.resets == [(0, 1), (0,), (1,)]
    assert np.array_equal(obs, initial) and done.all()
    assert rewards.tolist() == [1., -3.]
    assert [info["decision_native_frames"] for info in infos] == [1, 3]
    assert [info["terminal_observation"].item() for info in infos] == [-1, -12]


def test_partial_step_rejects_invalid_input_before_acting():
    view = make_view()
    view.reset()
    for active in ((), (0, 0), (-1,), (2,)):
        with pytest.raises(ValueError):
            view.step_active([1, 2], active, last=False)
    with pytest.raises(ValueError):
        view.step_active([1], (0,), last=True)
    view.step_async([1, 2])
    with pytest.raises(RuntimeError):
        view.step_active([2, 3], (0,), last=True)
    assert not view.env.steps
    view.step_wait()
    assert view.env.actions[0]["player_0"] == 1
