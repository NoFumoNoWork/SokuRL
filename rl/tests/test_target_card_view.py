from types import SimpleNamespace

from gymnasium import spaces
import numpy as np
import pytest

from soku_rl.env.encoding import decode_action, encode_action
from soku_rl.policy.action65 import INDEX
from soku_rl.rl import target_card_view as target
from soku_rl.rl.card_hand_residual import HAND_START
from soku_rl.rl.danger_contract import NUMERIC
from soku_rl.rl.factual65_policy import Action65View
from soku_rl.rl.target_card_bc import target_card_labels
from soku_rl.rl.target_card_view import CardPreparation, TargetCardView


NEUTRAL = encode_action((0,) * 8)
PUNCH = encode_action((0, 0, 1, 0, 0, 0, 0, 0))
HAND = ((100, 1), (101, 1), (101, 1), (202, 5), (103, 1))


def test_preparation_reserves_grid_and_nonempty_executor_words():
    pending = CardPreparation()
    pending.request(HAND, 4)
    hand = HAND
    pulses = []
    for frame in range(16):
        reserved = frame in (0, 6, 10)
        original = PUNCH if frame == 1 else NEUTRAL
        command = pending.insert(original, frame=frame, decision_frame=reserved, hitstop=frame == 3)
        if command != original:
            assert original == NEUTRAL
            assert decode_action(command).inputs == (0, 0, 0, 0, 0, 0, 1, 0)
            pulses.append(frame)
            hand = hand[1:] + hand[:1]
        pending.observe(hand)
    assert pulses == [2, 5, 7, 9]
    assert hand[0] == HAND[4]
    assert pending.remaining == 0


def test_unconfirmed_pulse_waits_for_release_and_unexpected_draw_cancels():
    pending = CardPreparation()
    pending.request(HAND[:4], 3)
    assert pending.insert(NEUTRAL, frame=1, decision_frame=False, hitstop=0) != NEUTRAL
    pending.observe(HAND[:4])
    assert pending.remaining == 3
    assert pending.insert(NEUTRAL, frame=2, decision_frame=False, hitstop=0) == NEUTRAL
    pending.observe(HAND)
    assert pending.remaining == 0


@pytest.mark.parametrize(("slot", "hand", "expected"), [
    (0, (), "absent"), (4, HAND[:4], "absent"),
    (3, HAND[:4], "insufficient_cost"), (1, HAND, "not_selected"),
    (0, ((202, 5), *HAND[1:]), None),
])
def test_cast_rejections(slot, hand, expected):
    assert target.cast_rejection(hand, slot) == expected


def test_view_keeps_executor_first_and_charges_cost_once(monkeypatch):
    view = object.__new__(TargetCardView)
    view.active_lanes = (0,)
    view.action_space = spaces.Discrete(target.PRIMARY_CHOICES * target.PREPARE_CHOICES)
    view.current = [object()]
    view.controllers = [SimpleNamespace(attack_busy=False, execution=None, active=None)]
    view.preparations = [CardPreparation()]
    view.episode_costs = np.zeros(1)
    view.cast_penalties = dict(absent=.05, insufficient_cost=.03, not_selected=.01)
    view.interface = SimpleNamespace(command=int, action=int)
    native = SimpleNamespace(world={"frame": 13}, players=[dict(cards=(202, 5, 100, 1) + (-1, 0) * 3, hitstop=0)])

    def start(self, actions):
        self.started = actions.tolist()
        self.subframe = 0

    def commands(self, actions):
        self.subframe += 1
        return np.array([NEUTRAL])

    monkeypatch.setattr(target, "decode_shared", lambda *args, **kwargs: native)
    monkeypatch.setattr(Action65View, "_start_decision", start)
    monkeypatch.setattr(Action65View, "_native_actions", commands)
    monkeypatch.setattr(Action65View, "_observe_native", lambda *args: None)
    view._start_decision(np.array([target.ORDINARY_ACTIONS * target.PREPARE_CHOICES + 2]))
    assert view.started == [INDEX["5move"]]
    first = view._native_actions(None)
    assert first.tolist() == [NEUTRAL]  # The first frame is reserved for the selected command.
    rewards, infos = np.zeros(1), [{}]
    view._observe_native([object()], rewards, [False], infos)
    assert rewards[0] == pytest.approx(-.03)
    assert infos[0]["target_cast_attempt"]["rejection"] == "insufficient_cost"
    native.world["frame"] = 14
    view.controllers[0].execution = object()  # Preserve scheduled neutral steps within ordinary commands.
    second = view._native_actions(None)
    assert second.tolist() == [NEUTRAL]
    view._observe_native([object()], rewards, [False], [{}])
    view.controllers[0].active = INDEX["5move"]  # Explicitly idle plans can supply real gaps.
    native.world["frame"] = 15
    third = view._native_actions(None)
    assert decode_action(third[0]).inputs[6] == 1
    assert rewards[0] == pytest.approx(-.03)


def test_bc_labels_only_final_rotation_into_the_cast_card():
    x = np.zeros((8, 1547), np.float32)
    x[:4, HAND_START:HAND_START + 10] = [101, 1, 100, 1, 202, 3, -1, 0, -1, 0]
    x[4:6, HAND_START:HAND_START + 10] = [100, 1, 202, 3, 101, 1, -1, 0, -1, 0]
    x[6:, HAND_START:HAND_START + 10] = [202, 3, 101, 1, 100, 1, -1, 0, -1, 0]
    x[2:, 8 + NUMERIC.index("win_count")] = 1
    seq = SimpleNamespace(
        observations=x, teacher=np.array([0, 0, 0, 1, 0, 1, 0, 2]),
        unavailable=np.zeros(8, dtype=bool), frames=np.arange(8) * 4,
        card_events=(dict(kind="confirmed_rotation", anchor=12, frame=13),
                     dict(kind="confirmed_rotation", anchor=20, frame=21)),
    )
    labels = target_card_labels(seq)
    assert np.flatnonzero(labels[:, 0] > 0).tolist() == [5]
    assert labels[3, 0] == -1
    assert labels[5, 0] == 2   # Card ID 202 was in the second visible slot.
    assert labels[5, 1] == 0   # Confirmed rotate, with no simultaneous cast.
    assert labels[7, 1] == 1
    x[6:, 8 + NUMERIC.index("win_count")] = 2
    assert not (target_card_labels(seq)[:, 0] > 0).any()
