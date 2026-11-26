from collections import Counter

import pytest

from train_target_card_bo3 import full_mix_plan, validate_curriculum


@pytest.mark.parametrize('arm', ('staged', 'mixed'))
def test_full_match_arms_have_identical_role_and_seat_budgets(arm):
    phases, lane_plans, lane_quotas = full_mix_plan(arm)
    by_role_seat = Counter()
    for (_, budget), lanes, quotas in zip(phases, lane_plans, lane_quotas):
        assert len(lanes) == len(quotas) == 6
        assert sum(quotas) == budget
        for (role, seat), quota in zip(lanes, quotas):
            by_role_seat[role, seat] += quota
    assert sum(budget for _, budget in phases) == 30
    assert by_role_seat == Counter({('MarisaGod', 0): 10, ('MarisaGod', 1): 10,
                                    ('MarisaPassive', 0): 5, ('MarisaPassive', 1): 5})


@pytest.mark.parametrize('arm', ('staged', 'mixed'))
def test_full_match_receipts_reject_wrong_role_or_over_quota(arm):
    phases, lane_plans, lane_quotas = full_mix_plan(arm)
    games = [dict(phase=phase, lane_id=lane, role=role)
             for phase, lanes in enumerate(lane_plans)
             for lane, (role, _) in enumerate(lanes)
             for _ in range(lane_quotas[phase][lane])]
    validate_curriculum(games, phases, 6, lane_plans, lane_quotas)
    wrong_role = [*games]
    wrong_role[0] = dict(wrong_role[0], role='MarisaPassive'
                         if games[0]['role'] == 'MarisaGod' else 'MarisaGod')
    with pytest.raises(ValueError, match='selected curriculum'):
        validate_curriculum(wrong_role, phases, 6, lane_plans, lane_quotas)
    with pytest.raises(ValueError, match='selected curriculum'):
        validate_curriculum([*games, games[0]], phases, 6, lane_plans, lane_quotas)


def test_bbbc_swap_uses_only_the_remaining_budget():
    phases, lanes, quotas = full_mix_plan('god4', 600 - 210)
    assert phases[0][1] == 390
    assert quotas == ((65,) * 6,)
    assert lanes == ((('MarisaGod', 0), ('MarisaGod', 1), ('MarisaGod', 0),
                      ('MarisaGod', 1), ('MarisaPassive', 0), ('MarisaPassive', 1)),)

    with pytest.raises(ValueError, match='multiple of six'):
        full_mix_plan('god4', 389)


def test_four_passive_replay_has_exact_budget_and_balanced_seats():
    phases, lanes, quotas = full_mix_plan('passive4', 390 - 210)
    assert phases[0][1] == 180
    assert quotas == ((30,) * 6,)
    assert Counter(lanes[0]) == Counter({('MarisaGod', 0): 1, ('MarisaGod', 1): 1,
                                       ('MarisaPassive', 0): 2, ('MarisaPassive', 1): 2})
    assert full_mix_plan('passive4')[2] == ((100,) * 6,)
    with pytest.raises(ValueError, match='multiple of six'):
        full_mix_plan('passive4', 179)


def test_passive_goal_resume_checks_role_total_and_allows_uneven_lanes():
    _, lanes, _ = full_mix_plan('passive4')
    phases = (('MarisaMixedFull', 120),)
    games = [dict(phase=0, lane_id=slot, role=lanes[0][slot][0])
             for slot, count in enumerate((33, 29, 31, 27, 75, 65)) for _ in range(count)]
    validate_curriculum(games, phases, 6, lanes, passive_match_goal=120)
    with pytest.raises(ValueError, match='exceeds the passive match goal'):
        validate_curriculum([*games, games[0]], phases, 6, lanes, passive_match_goal=120)
