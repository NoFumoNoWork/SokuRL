from dataclasses import replace
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv

from soku_rl.env.observation.shared_native import (
    SCHEMA, SHARED_FEATURES, assemble_shared, decode_shared,
)
from soku_rl.rl.danger_contract import NUMERIC
from soku_rl.rl.target_card_view import OPPONENT_HP_INDEX, REJECTIONS, TargetCardView
from train_target_card_bo3 import SlotHistoryView
from test_command_panel import compiler
from test_teacher_shared_native import native_example, public_example


def observation(seat, enemy_hp):
    raw = native_example()
    raw.players[seat]["hp"] = 7200
    raw.players[1-seat]["hp"] = enemy_hp
    relative = replace(raw, players=(raw.players[seat], raw.players[1-seat]))
    public = public_example(relative)
    # The upstream public history has a second (normalized) copy of both gauges.
    history = public[:-64].reshape(8, -1)
    history[:, 180:182] = [7200 / 10000, enemy_hp / 10000]
    return assemble_shared(public, relative, public_frame=0)


class SeatFixture(gym.Env):
    action_space = gym.spaces.Discrete(1)
    observation_space = gym.spaces.Box(-np.inf, np.inf, (SHARED_FEATURES,), np.float32)
    metadata = {}

    def __init__(self, seat):
        self.seat = seat
        self.enemy_hp = 10000

    def reset(self, *, seed=None, options=None):
        return observation(self.seat, self.enemy_hp), {"segment": 1}


@pytest.mark.parametrize("seat", (0, 1))
@pytest.mark.parametrize("masked", (True, False))
def test_enemy_hp_across_packed_and_terminal_observations(seat, masked):
    fixture = SeatFixture(seat)
    env = DummyVecEnv([lambda: fixture])
    env.slots = [0]
    commands = TargetCardView(env, None, compiler().package,
                              cast_penalties=dict.fromkeys(REJECTIONS, 0.), mask_opponent_hp=masked)
    book = SimpleNamespace(frame=0, student_seat=seat, records=[], available=(True, True))
    history = SlotHistoryView(commands, {0: book}, {})
    try:
        original = history.reset()
        fixture.enemy_hp = 1300
        changed = history.reset()
        expected_hp = 10000 if masked else 1300
        assert decode_shared(commands.current[0], schema=SCHEMA).players[1]["hp"] == 1300
        assert changed[0, 8 + NUMERIC.index("hp")] == 7200
        assert changed[0, OPPONENT_HP_INDEX] == commands.policy_observations[0, OPPONENT_HP_INDEX] == expected_hp
        expected = original.copy()
        expected[0, OPPONENT_HP_INDEX] = expected_hp
        np.testing.assert_array_equal(changed, expected)

        commands.terminal_context[0] = commands.controllers[0].context()
        terminal = commands._terminal_observation(observation(seat, 0), 0)
        assert terminal[OPPONENT_HP_INDEX] == (10000 if masked else 0)
        assert terminal[8 + NUMERIC.index("hp")] == 7200
        assert ("opponent_hp" in commands.observation_contract()) == masked
    finally:
        history.close()
