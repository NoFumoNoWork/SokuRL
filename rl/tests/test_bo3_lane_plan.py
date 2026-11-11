"""Offline config checks; no opponent construction, games or training."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from soku_rl.rl.bo3_lane_plan import validate_config


@pytest.fixture
def config():
    return json.loads((Path(__file__).resolve().parents[1] / 'config/bo3_fixed_lane_plan.json').read_text())


def test_four_explicit_fixed_seats_and_existing_opponent_bindings(config):
    before = deepcopy(config)
    lanes = validate_config(config)
    assert [(x.opponent, x.student_seat, x.opponent_seat) for x in lanes] == [
        ('MarisaGod', 0, 1), ('MarisaGod', 1, 0),
        ('MarisaPassive', 0, 1), ('MarisaPassive', 1, 0)]
    assert all(x.characters == (1, 1) for x in lanes)
    assert lanes[0].opponent_binding == ('soku_rl.rl.cross_teaching.OriginalGodPolicy', '01_marisa_main.ai')
    assert lanes[2].opponent_binding == ('soku_rl.rl.passive_opponents.PassiveOpponent', 'evasive_keepaway')
    assert all(x.matches is None for x in lanes)
    assert config == before
    with pytest.raises(ValueError, match='selection pending'):
        validate_config(config, require_ready=True)


@pytest.mark.parametrize('candidate', ['BC4200', 'PPO1600'])
def test_ready_requires_explicit_budget_and_candidate(config, candidate):
    config['initialization'] = candidate
    with pytest.raises(ValueError, match='budget'):
        validate_config(config, require_ready=True)
    for row in config['lanes']:
        row['matches'] = 3
    assert sum(x.matches for x in validate_config(config, require_ready=True)) == 12


@pytest.mark.parametrize('key,value', [
    ('timeout', 'student_match_forfeit'), ('hp_lead_timeout_win', True),
    ('hp_lead_timeout_win', 0), ('score_confirmation', 'ack'),
    ('budget_unit', 'rounds'), ('wins_required', True),
    ('wins_required', 3), ('round_limit_frames', 0), ('round_limit_frames', 4.5)])
def test_reject_semantic_changes(config, key, value):
    config['rules'][key] = value
    with pytest.raises(ValueError):
        validate_config(config)


@pytest.mark.parametrize('cap', [0, 5, True, 4.0])
def test_bounded_native_configuration(config, cap):
    config['max_native'] = cap
    with pytest.raises(ValueError):
        validate_config(config)


@pytest.mark.parametrize('key,value', [('student_seat', True), ('student_seat', 2),
    ('lane_id', 'floating-seat'), ('opponent', 'evasive_peck'),
    ('matches', -1), ('matches', True), ('matches', 1.5)])
def test_invalid_lane(config, key, value):
    config['lanes'][0][key] = value
    with pytest.raises(ValueError):
        validate_config(config)


def test_duplicate_lane_and_partial_budget_rejected(config):
    duplicate = deepcopy(config)
    duplicate['lanes'][1] = deepcopy(duplicate['lanes'][0])
    with pytest.raises(ValueError, match='both fixed seats'):
        validate_config(duplicate)
    config['lanes'][0]['matches'] = 10
    with pytest.raises(ValueError, match='Partial'):
        validate_config(config)


def test_unknown_fields_and_unselected_candidate_rejected(config):
    config['teacher_true_actions'] = True
    with pytest.raises(ValueError, match='exact keys'):
        validate_config(config)
    del config['teacher_true_actions']
    config['initialization'] = 'newBC'
    with pytest.raises(ValueError, match='candidate'):
        validate_config(config)
