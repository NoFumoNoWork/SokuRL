"""800-cap recovery must lose through the native BO3 forfeit path."""
import pytest

from sokurl_platform.match_state import MatchState
from soku_rl.rl.bo3_contract import BO3Accounting, BO3Config, ContinuityError
from soku_rl.rl.bo3_result_reward import BO3ResultReward, BO3ResultRewardConfig


def state(frame, hp=(10000, 500), scores=(0, 0), round_id=0):
    return MatchState(1, round_id, frame, scores, hp, 'battle')


@pytest.mark.parametrize('seat', (0, 1))
def test_recovery_requests_student_forfeit_but_only_native_score_counts(seat):
    own = [10000, 500] if seat == 0 else [500, 10000]
    book = BO3Accounting(seat, BO3Config(spirit_cap_recovery_loss=True))
    book.observe(state(0, tuple(own)))
    assert not book.observe(state(959, tuple(own))).request_forfeit
    request = book.observe(state(960, tuple(own)), spirit_cap_recovered=True)
    assert request.request_forfeit and request.reason == 'spirit_cap_recovered'
    assert request.scores == (0, 0)
    wrong = list(own)
    wrong[1-seat] = 0
    with pytest.raises(ContinuityError, match='losing seat'):
        book.observe(state(960, tuple(wrong)), synthetic_hp_zero=True)
    own[seat] = 0
    book.observe(state(960, tuple(own)), synthetic_hp_zero=True)
    score = [0, 0]
    score[1-seat] = 1
    confirmed = book.observe(state(961, tuple(own), tuple(score)), synthetic_hp_zero=True)
    assert confirmed.round_winner == 1-seat
    assert book.rounds[0]['reason'] == 'spirit_cap_recovered'
    reward = BO3ResultReward(seat, BO3ResultRewardConfig(-10000, 10000, -10000, 10000))
    assert reward.step(confirmed).reward == -1


def test_native_ko_takes_priority_over_same_frame_recovery():
    book = BO3Accounting(0, BO3Config(spirit_cap_recovery_loss=True))
    book.observe(state(0))
    result = book.observe(state(960, (10000, 0)), spirit_cap_recovered=True)
    assert result.reason == 'ko' and not result.request_forfeit


def test_recovery_signal_requires_explicit_course():
    book = BO3Accounting(0)
    book.observe(state(0))
    with pytest.raises(ValueError, match='Unconfigured'):
        book.observe(state(1), spirit_cap_recovered=True)
