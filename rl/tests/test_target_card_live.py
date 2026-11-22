"""The live target-card adapter keeps the trained decision and rotation clocks."""
from types import SimpleNamespace

import numpy as np
import torch

from soku_rl.env.encoding import decode_action, encode_action
from soku_rl.play import target_card_live as live
from soku_rl.policy.action65 import INDEX
from soku_rl.rl.target_card_view import ORDINARY_ACTIONS, PREPARE_CHOICES


class Policy:
    oge = None
    lstm_hidden_state_shape = (2, 1, 256)

    def __init__(self):
        self.actions = [INDEX['5move'] * PREPARE_CHOICES + 2,
                        ORDINARY_ACTIONS * PREPARE_CHOICES]
        self.starts = []

    def get_distribution(self, obs, state, starts):
        self.starts.append(bool(starts[0]))
        assert tuple(obs.shape) == (1, live.OBSERVATION_WIDTH)
        action = self.actions.pop(0)
        return SimpleNamespace(get_actions=lambda **_: torch.tensor([action])), state


class Model:
    observation_space = SimpleNamespace(shape=(live.OBSERVATION_WIDTH,))
    action_space = SimpleNamespace(n=live.ACTION_COUNT)

    def __init__(self):
        self.policy = Policy()


class Controller:
    def __init__(self, *_):
        self.reset()

    def reset(self):
        self.selected = []
        self.execution = None
        self.active = INDEX['5move']

    def context(self):
        return (0., 0., 0., 0.)

    def observe(self, *_):
        pass

    @property
    def attack_busy(self):
        return False

    def select(self, choice, state):
        self.selected.append(choice)
        self.active = choice

    def tick(self, state):
        return encode_action((0,) * 8)


class Builder:
    def __init__(self, *_args, **_kwargs):
        pass

    def reset(self):
        pass

    def build(self, *_args, **_kwargs):
        return np.zeros(1481, np.float32)


def test_target_card_live_rotates_then_casts_on_four_frame_grid(monkeypatch):
    monkeypatch.setattr(live, 'TargetCardPPO', Model)
    monkeypatch.setattr(live, 'Action65Controller', Controller)
    monkeypatch.setattr(live, 'SourceCommandCompiler', lambda package: package)
    monkeypatch.setattr(live, 'DangerBuilder', Builder)
    monkeypatch.setattr(live, 'decode_shared', lambda shared, **_: shared.native)
    monkeypatch.setattr(live, 'control_state', lambda shared, segment:
                        dict(frame=shared.native.world['frame'], segment=segment))

    actor = live.TargetCardLiveActor(Model(), None)
    history = np.zeros(222, np.float32)
    history[:2] = -1
    original = (100, 1, 101, 1) + (-1, 0) * 3
    rotated = (101, 1, 100, 1) + (-1, 0) * 3

    class Frame:
        def __init__(self, frame, hand):
            player = dict(char=1, x=100., y=0., act=0, act_block=0, frame=frame,
                          cards=hand, hitstop=0)
            self.native = SimpleNamespace(world={'frame': frame}, players=[player, player])
        def __getitem__(self, key):
            return np.zeros(1832, np.float32)[key]

    replies = [actor.advance(Frame(frame, original if frame < 2 else rotated),
                             segment=1, card_history=history) for frame in range(5)]
    assert actor.controller.selected == [INDEX['5move'], INDEX['use_card']]
    assert [bool(decode_action(encode_action(tuple(row['keys']))).inputs[6]) for row in replies] == [False, True, False, False, False]
    assert actor.preparation.remaining == 0
    assert actor.model.policy.starts == [True, False]
    assert actor.decisions == 2
