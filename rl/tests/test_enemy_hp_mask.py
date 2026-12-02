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
from train_target_card_bo3 import SlotHistoryView, build_parser, mask_passive_corner_hp
from test_command_panel import compiler
from test_teacher_shared_native import native_example, public_example


def observation(seat, enemy_hp, positions=None):
    raw = native_example()
    raw.players[seat]["hp"] = 7200
    raw.players[1-seat]["hp"] = enemy_hp
    if positions is not None:
        raw.players[seat]["x"], raw.players[1-seat]["x"] = positions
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


@pytest.mark.parametrize("seat", (0, 1))
@pytest.mark.parametrize("flag,expected_at_corner", [
    ("--passive-corner-break-credit", 10000), ("--mask-passive-corner-hp", 10000),
    ("--passive-no-chip-visible-hp", 4342),
])
def test_corner_mask_uses_current_seat_phase_and_geometry(seat, flag, expected_at_corner):
    args = build_parser().parse_args(["named", "bridge", "output", "--bridge-sha", "sha", flag])
    env = DummyVecEnv([lambda: SeatFixture(seat)])
    env.slots = [3]
    passive = {False: True, True: False}
    def phase(slot, terminal):
        assert slot == 3
        return passive[terminal]

    commands = TargetCardView(env, None, compiler().package,
                              cast_penalties=dict.fromkeys(REJECTIONS, 0.),
                              passive_corner_mask=phase if mask_passive_corner_hp(args) else None)
    try:
        commands.reset()
        for positions, expected in (((200, 100), expected_at_corner), ((1020, 1180), expected_at_corner),
                                    ((261, 100), 4342), ((600, 700), 4342)):
            current = observation(seat, 4342, positions)
            row, = commands._encode([current])
            assert row[OPPONENT_HP_INDEX] == commands.policy_observations[0, OPPONENT_HP_INDEX] == expected
            assert decode_shared(current, schema=SCHEMA).players[1]["hp"] == 4342
        corner = observation(seat, 4342, (200, 100))
        commands.terminal_context[0] = commands.controllers[0].context()
        assert commands._terminal_observation(corner, 0)[OPPONENT_HP_INDEX] == 4342
        passive.update({False: False, True: True})
        assert commands._encode([corner])[0, OPPONENT_HP_INDEX] == 4342
        assert commands._terminal_observation(corner, 0)[OPPONENT_HP_INDEX] == expected_at_corner
    finally:
        commands.close()


@pytest.mark.parametrize('masked_flag', ['--passive-corner-break-credit', '--mask-passive-corner-hp'])
def test_no_chip_visible_hp_rejects_masked_presets(masked_flag):
    args = build_parser().parse_args(['named', 'bridge', 'output', '--bridge-sha', 'sha',
                                      '--passive-no-chip-visible-hp', masked_flag])
    with pytest.raises(ValueError, match='conflicts'):
        mask_passive_corner_hp(args)
