"""Curriculum goal accounting uses real damage and native score confirmation."""
import pytest

from sokurl_platform.match_state import MatchState
from soku_rl.rl.bo3_contract import BO3Accounting, BO3Config, ContinuityError
from soku_rl.rl.bo3_result_reward import BO3ResultReward, BO3ResultRewardConfig


def state(frame, hp=(10000, 10000), scores=(0, 0), round_id=0):
    return MatchState(1, round_id, frame, scores, hp, 'battle')


@pytest.mark.parametrize('seat', (0, 1))
def test_real_damage_goal_requests_opponent_forfeit_and_confirms_score(seat):
    book = BO3Accounting(seat, BO3Config(round_limit_frames=7200, damage_goal_hp=1000))
    book.observe(state(0))
    hp = [10000, 10000]
    hp[1-seat] = 9100
    assert not book.observe(state(10, tuple(hp))).request_forfeit
    hp[1-seat] = 9000
    reached = book.observe(state(11, tuple(hp)))
    assert reached.request_forfeit and reached.reason == 'damage_goal'
    assert reached.scores == (0, 0) and reached.damage_dealt == 100
    assert not book.observe(state(11, tuple(hp))).request_forfeit
    hp[1-seat] = 0
    book.observe(state(11, tuple(hp)), synthetic_hp_zero=True)
    scores = [0, 0]
    scores[seat] = 1
    confirmed = book.observe(state(12, tuple(hp), tuple(scores)), synthetic_hp_zero=True)
    assert confirmed.round_winner == seat and confirmed.damage_dealt == 0
    assert book.rounds[0]['reason'] == 'damage_goal'
    assert book.rounds[0]['damage_dealt'] == 1000
    reward = BO3ResultReward(seat, BO3ResultRewardConfig(-10000, 10000, -10000, 10000))
    assert reward.step(confirmed).reward == 0


def test_ko_precedes_goal_and_timeout_when_simultaneous():
    book = BO3Accounting(0, BO3Config(round_limit_frames=7200, damage_goal_hp=1000))
    book.observe(state(0))
    step = book.observe(state(7200, hp=(10000, 0)))
    assert not step.request_forfeit and step.reason == 'ko'


def test_full_hp_goal_requires_actual_ko_despite_healing_and_repeat_damage():
    book = BO3Accounting(0, BO3Config(round_limit_frames=7200, damage_goal_hp=10000))
    book.observe(state(0))
    book.observe(state(1, hp=(10000, 1000)))
    book.observe(state(2, hp=(10000, 5000)))
    step = book.observe(state(3, hp=(10000, 1000)))
    assert book.round_damage_dealt == 13000 and not step.request_forfeit
    step = book.observe(state(4, hp=(10000, 0)))
    assert step.reason == 'ko' and not step.request_forfeit


@pytest.mark.parametrize('goal', (3000, 6000))
def test_intermediate_goals_use_current_round_hp(goal):
    book = BO3Accounting(0, BO3Config(damage_goal_hp=goal))
    book.observe(state(0))
    assert not book.observe(state(1, hp=(10000, 10001-goal))).request_forfeit
    step = book.observe(state(2, hp=(10000, 10000-goal)))
    assert step.request_forfeit and step.reason == 'damage_goal'


def test_goal_cannot_use_wrong_synthetic_seat_or_fabricated_score():
    book = BO3Accounting(0, BO3Config(damage_goal_hp=1000))
    book.observe(state(0))
    book.observe(state(1, hp=(10000, 9000)))
    with pytest.raises(ContinuityError, match='losing seat'):
        book.observe(state(1, hp=(0, 9000)), synthetic_hp_zero=True)
    with pytest.raises(ContinuityError, match='contradicts'):
        book.observe(state(2, hp=(10000, 0), scores=(0, 1)), synthetic_hp_zero=True)
    assert book.scores == (0, 0)


def test_goal_requires_net_hp_loss_even_when_cumulative_damage_crosses_it():
    book = BO3Accounting(0, BO3Config(damage_goal_hp=1000))
    book.observe(state(0))
    book.observe(state(1, hp=(10000, 9400)))
    book.observe(state(2, hp=(10000, 9600)))
    step = book.observe(state(3, hp=(10000, 9200)))
    assert not step.request_forfeit and book.round_damage_dealt == 1000
    step = book.observe(state(4, hp=(10000, 9000)))
    assert step.request_forfeit and book.round_damage_dealt == 1200


@pytest.mark.parametrize('bad', (True, 0, 10001))
def test_invalid_goal_rejected(bad):
    with pytest.raises(ValueError, match='Damage goal'):
        BO3Config(damage_goal_hp=bad)
