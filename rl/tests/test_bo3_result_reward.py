"""Arbitrary arithmetic fixtures below are NOT proposed experiment values."""
from dataclasses import replace

import pytest

from sokurl_platform.match_state import MatchState
from soku_rl.rl.bo3_contract import BO3Accounting, BO3Config, BO3Step
from soku_rl.rl.bo3_result_reward import BO3ResultReward, BO3ResultRewardConfig


def configured(seat):
    return BO3ResultReward(seat, BO3ResultRewardConfig(-7., 13., -17., 10.))


@pytest.mark.parametrize('seat', [0, 1])
def test_real_accounting_timeout_penalty_confirmation_and_final_addition(seat):
    book = BO3Accounting(seat, BO3Config(320))
    reward = configured(seat)
    def observe(frame, round, scores, hp=(10000, 10000), synthetic=False):
        step = book.observe(MatchState(1, round, frame, tuple(scores), tuple(hp), 'battle'),
                            synthetic_hp_zero=synthetic)
        return step, reward.step(step)
    observe(0, 0, (0, 0))
    request, parts = observe(320, 0, (0, 0))
    assert request.request_forfeit and parts.reward == 0
    hp = [10000, 10000]; hp[seat] = 0
    scores = [0, 0]; scores[1-seat] = 1
    step, parts = observe(321, 1, scores, hp, True)
    assert step.damage_taken == 0 and not step.terminated
    assert parts.round_forfeit_hp == -7 and parts.match_terminal_hp == 0
    assert parts.reward == -.7
    assert reward.step(step).reward == 0
    assert observe(400, 1, scores, hp)[1].reward == 0
    assert observe(553, 1, scores)[1].reward == 0
    assert observe(873, 1, scores)[1].reward == 0
    scores[1-seat] = 2
    step, parts = observe(874, 2, scores, hp, True)
    assert step.terminated and parts.round_forfeit_hp == -7
    assert parts.match_terminal_hp == -17 and parts.reward == -2.4
    assert reward.step(step).reward == 0
    assert observe(874, 2, scores, hp)[1].reward == 0
    assert reward.step(book.interrupt('after final')).reward == 0


@pytest.mark.parametrize('seat', [0, 1])
def test_ko_round_has_no_invented_round_bonus_match_pays_once(seat):
    reward = configured(seat)
    scores = [0, 0]; scores[seat] = 1
    first = BO3Step('between_rounds', tuple(scores), ('round_finished',),
                    round_winner=seat, reason='ko', damage_dealt=10000)
    assert reward.step(first).reward == 0  # HP shaping is separate.
    scores[seat] = 2
    last = replace(first, phase='finished', scores=tuple(scores),
                   events=('round_finished', 'match_finished'), match_winner=seat, terminated=True)
    parts = reward.step(last)
    assert parts.round_forfeit_hp == 0 and parts.match_terminal_hp == 13 and parts.reward == 1.3
    assert reward.step(last).reward == 0


def test_one_round_result_reward_uses_first_confirmed_native_score():
    book = BO3Accounting(0, BO3Config(900, wins_required=1))
    reward = BO3ResultReward(0, BO3ResultRewardConfig(-10000., 10000., -10000., 10000.),
                            wins_required=1)
    book.observe(MatchState(1, 0, 0, (0, 0), (10000, 500), 'battle'))
    book.observe(MatchState(1, 0, 200, (0, 0), (10000, 0), 'battle'))
    step = book.observe(MatchState(1, 1, 201, (1, 0), (10000, 0), 'battle'))
    assert step.terminated and len(book.rounds) == 1
    assert reward.step(step).reward == 1
    assert reward.step(step).reward == 0


def test_ipc_truncation_does_not_fabricate_loss():
    reward = configured(0)
    assert reward.step(BO3Step('interrupted', (0, 0), ('match_interrupted',),
                               reason='transport failure', truncated=True)).reward == 0


@pytest.mark.parametrize('values', [(1, 2, -3, 4), (-1, -2, -3, 4),
    (-1, 2, 3, 4), (-1, 2, -3, 0), (True, 2, -3, 4),
    (-1, float('nan'), -3, 4), (-1, 2, -3, float('inf'))])
def test_invalid_coefficients(values):
    with pytest.raises(ValueError):
        BO3ResultRewardConfig(*values)


def test_no_defaults_and_zero_is_explicit_disable():
    with pytest.raises(TypeError):
        BO3ResultRewardConfig()
    cfg = BO3ResultRewardConfig(0, 0, 0, 1)
    step = BO3Step('between_rounds', (0, 1), ('round_finished',), round_winner=1, reason='timeout')
    assert BO3ResultReward(0, cfg).step(step).reward == 0


@pytest.mark.parametrize('changes', [dict(scores=(0, 2)), dict(round_winner=0),
    dict(events=('match_finished',)), dict(terminated=True), dict(reason='unknown')])
def test_invalid_event_is_transactional(changes):
    reward = configured(0)
    valid = BO3Step('between_rounds', (0, 1), ('round_finished',), round_winner=1, reason='timeout')
    with pytest.raises(ValueError):
        reward.step(replace(valid, **changes))
    assert reward.scores == (0, 0) and not reward.seen
    assert reward.step(valid).reward == -.7


def test_conflicting_duplicate_rejected():
    reward = configured(0)
    step = BO3Step('between_rounds', (0, 1), ('round_finished',), round_winner=1, reason='timeout')
    reward.step(step)
    with pytest.raises(ValueError, match='conflicting'):
        reward.step(replace(step, reason='ko'))
