from copy import deepcopy

import pytest

from soku_rl.rl.bo3_lfo_inverse import audit_card_events, infer_card_events


def player(cards, *, action=0):
    return dict(char=1, act=action, skills=[0]*16,
                cards=[value for pair in [*cards, *[(-1, -1)]*(5-len(cards))]
                       for value in pair])


def row(frame, learner, *, round_number=0):
    return dict(frame=frame, round=round_number, scores=[0, round_number],
                world={}, players=[learner, player([])])


def test_rotation_and_affordable_observed_spell_have_distinct_pre_frames():
    cards = [(0, 1), (200, 3), (101, 1)]
    first = player(cards)
    rotated = player(cards[1:]+cards[:1])
    used = player([], action=600)
    candidates = infer_card_events([row(0, first), row(1, rotated), row(2, used)])
    assert candidates == [
        dict(frame=0, seat=0, action=63, card_id=200, kind='selection'),
        dict(frame=1, seat=0, action=64, card_id=200, kind='battle_spell'),
    ]
    keys = [[0]*8, [0]*8]
    pressed = deepcopy(keys)
    pressed[0][6] = 1
    audit = [dict(frame=0, keys=pressed, source='audit_only_not_lfo'),
             dict(frame=1, keys=keys, source='audit_only_not_lfo')]
    report = audit_card_events(candidates, audit)
    assert report['63']['on_grid_matches'] == 1
    assert report['64']['audited_matches'] == 0
    assert candidates[1]['action'] == 64


def test_discard_no_card_label_and_round_boundary_does_not_label_rotation():
    start = player([(0, 1), (200, 3)])
    discard = player([(200, 3)])
    rotate = player([(200, 3), (0, 1)])
    assert infer_card_events([row(0, start), row(1, discard)]) == []
    assert infer_card_events([row(0, start), row(1, rotate, round_number=1)]) == []


def test_discontinuous_or_input_bearing_records_rejected():
    start = player([])
    with pytest.raises(ValueError, match='continuous'):
        infer_card_events([row(0, start), row(2, start)])
    with pytest.raises(ValueError, match='observation-only'):
        infer_card_events([row(0, dict(start, keys=[]))])
