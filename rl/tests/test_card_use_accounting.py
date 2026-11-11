"""No engine runs. Optional real observation replay is read-only and explicit."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from soku_rl.rl.card_use_accounting import CardUseAccounting


def players(card=103):
    return [dict(char=1, act=0, cards=[card, 1]+[-1]*8,
                 skills=[0]*4+[-1]*12) for _ in range(2)]


def event(frame, seat, action, scope=1, **changes):
    return dict(kind='ACTION_TRANSITION', frame=frame, segment=1, attacker_seat=seat,
                action_before=0, action_after=action, accepted=True, lineage='DIRECT',
                native_input_scope=scope, attack_instance=scope, **changes)


@pytest.mark.parametrize('seat', [0, 1])
def test_skill_direct_normal_action_upgrade_and_removal(seat):
    book = CardUseAccounting(seat, 1)
    a = players(101); book.observe(0, a, complete=True)
    b = deepcopy(a); b[seat]['cards'] = [-1]*10
    b[seat]['skills'][1] = 1; b[seat]['act'] = 520
    book.observe(1, b, complete=True)
    book.observe(2, b, complete=True)
    result = book.summary()
    assert result['student_card_uses'] == 1 and result['teacher_card_uses'] == 0
    assert result['student_card_uses_by_kind'] == dict(system=0, skill=1, battle_spell=0)


def test_f_attempt_and_weather_hand_loss_are_not_uses():
    book = CardUseAccounting(0, 1); a = players(); book.observe(0, a, complete=True)
    a[0]['spellcard'] = 1  # Extra input field is deliberately ignored.
    book.observe(1, a, complete=True)
    a[0]['cards'] = [-1]*10
    book.observe(2, a, complete=True)
    assert book.summary()['student_card_uses'] == 0


@pytest.mark.parametrize('card,action,kind', [(103, 690, 'skill'), (0, 691, 'system'),
                                          (3, 695, 'system'), (200, 600, 'battle_spell')])
def test_accepted_activation_and_later_consumption_not_double_counted(card, action, kind):
    book = CardUseAccounting(0, 1); a = players(card); book.observe(0, a, complete=True)
    a[0]['act'] = action
    e = event(1, 0, action)
    book.observe(1, a, [e, e], complete=True)
    a[0]['cards'] = [-1]*10
    if kind == 'skill': a[0]['skills'][card-100] += 1
    book.observe(2, a, complete=True)
    assert book.summary()['student_card_uses'] == 1
    assert book.summary()['student_card_uses_by_kind'][kind] == 1


def test_spell_cost_three_cards_is_one_use_and_alt_effect_not_second_use():
    book = CardUseAccounting(0, 1); a = players(200)
    a[0]['cards'] = [200, 3, 100, 1, 101, 1, -1, -1, -1, -1]
    book.observe(0, a, complete=True)
    a[0]['cards'] = [-1]*10; a[0]['act'] = 600
    book.observe(1, a, [event(1, 0, 600)], complete=True)
    a[0]['act'] = 650
    book.observe(2, a, [event(2, 0, 650, 2)], complete=True)
    assert book.summary()['student_card_uses'] == 1


def test_spell_damage_follows_native_root_and_keeps_hit_and_chip_separate():
    book = CardUseAccounting(0, 1)
    a = players(200)
    book.observe(0, a, complete=True)
    a[0]['act'], a[0]['cards'] = 600, [-1]*10
    book.observe(1, a, [event(1, 0, 600, 42)], complete=True)
    a[0]['act'] = 400
    hit = dict(kind='HIT_RESOLUTION', frame=2, segment=1, attacker_seat=0, defender_seat=1,
               attack_instance=42, lineage='CHILD', hp_before=10000, hp_after=9750)
    chip = dict(hit, kind='BLOCK_HIGH_RESOLUTION', hp_before=9750, hp_after=9700)
    book.observe(2, a, [hit, chip, dict(hit, attack_instance=43), dict(hit, lineage='UNKNOWN')], complete=True)
    damage = book.summary()['student_spell_damage']
    assert damage['by_card']['200'] == dict(casts=1, bound_casts=1, damaging_casts=1,
                                          hit_damage=250, chip_damage=50)
    assert damage['hit_damage'] == 250 and damage['chip_damage'] == 50


def test_failed_setter_and_no_scope_do_not_confirm_activation():
    book = CardUseAccounting(0, 1); a = players(); book.observe(0, a, complete=True)
    rejected = event(1, 0, 690); rejected['accepted'] = False
    noscope = event(1, 0, 690, 2); noscope['native_input_scope'] = None
    book.observe(1, a, [rejected, noscope], complete=True)
    assert book.summary()['student_card_uses'] == 0


def test_missing_frames_or_capture_are_null_not_zero():
    book = CardUseAccounting(0, 1)
    assert book.summary()['student_card_uses'] is None
    a = players(); book.observe(0, a, complete=True); book.observe(2, a, complete=True)
    assert book.summary()['student_card_uses'] is None
    book = CardUseAccounting(0, 1); book.observe(0, a, complete=False)
    assert book.summary()['teacher_card_uses_by_kind'] is None


def test_alignment_rejection_preserves_state_and_counters():
    book = CardUseAccounting(0, 1); a = players(); book.observe(0, a, complete=True)
    with pytest.raises(ValueError, match='frame/segment'):
        book.observe(1, a, [event(2, 0, 690)], complete=True)
    assert book.frame == 0 and not book.records


def test_native_teacher_demo_observation_replay_two_skills():
    path = Path('P:/SokuRL/runs/bo3-lfo-preparation-20261111/teacher-card-demo/observations.jsonl')
    if not path.is_file():
        pytest.skip('External native teacher-card-demo is not installed')
    book = CardUseAccounting(0, 1)
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            book.observe(row['frame'], row['players'], complete=True)
    result = book.summary()
    assert result['student_card_uses'] == result['teacher_card_uses'] == 1
    assert [(e['frame'], e['seat'], e['card_id'], e['kind']) for e in book.records] == [
        (1595, 0, 103, 'skill'), (3425, 1, 101, 'skill')]
    assert result['teacher_card_uses_by_kind']['battle_spell'] == 0
