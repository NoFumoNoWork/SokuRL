"""Synthetic facts only: no engine, IPC, games or training."""
from copy import deepcopy

import pytest
from sokurl_platform.match_state import MatchState
from soku_rl.rl.bo3_contract import BO3Accounting, BO3Config, ContinuityError, passive_opponent_contract
from soku_rl.rl.bo3_result_reward import BO3ResultReward, BO3ResultRewardConfig


def fact(frame=0, round=0, scores=(0,0), hp=(10000,10000), phase='battle', match=1):
    return MatchState(match,round,frame,scores,hp,phase)


def test_terminal_requirement_rolls_back_proposed_round_and_can_retry():
    book = BO3Accounting(0)
    book.observe(fact())
    before = deepcopy(book.__dict__)
    next_round = fact(1, round=1, scores=(1, 0), hp=(10000, 0))
    with pytest.raises(ContinuityError, match='did not confirm'):
        book.observe(next_round, require_terminal=True)
    assert book.__dict__ == before
    step = book.observe(next_round)
    assert step.events == ('awaiting_native_score', 'round_finished')
    assert len(book.rounds) == 1


def test_one_native_score_ends_opt_in_round_episode_before_bo3_postmatch():
    book = BO3Accounting(0, BO3Config(round_limit_frames=900, wins_required=1))
    book.observe(fact())
    assert book.observe(fact(900)).request_forfeit
    book.observe(fact(900, hp=(0, 10000)), synthetic_hp_zero=True)
    step = book.observe(fact(901, round=1, scores=(0, 1), hp=(0, 10000)),
                        synthetic_hp_zero=True)
    assert step.terminated and step.match_winner == 1
    assert step.events[-2:] == ('round_finished', 'match_finished')
    assert len(book.rounds) == 1 and book.rounds[0]['reason'] == 'timeout'


@pytest.mark.parametrize('seat', [0,1])
@pytest.mark.parametrize('hp', [(10000,1),(1,10000),(5000,5000)])
def test_timeout_always_forfeits_student_and_never_fabricates_score(seat,hp):
    book = BO3Accounting(seat); book.observe(fact())
    step = book.observe(fact(7200,hp=hp))
    assert step.request_forfeit and step.reason == 'timeout'
    assert step.scores == (0,0) and step.round_winner is None and not step.terminated
    assert not book.observe(fact(7200,hp=hp)).request_forfeit
    forced = list(hp); forced[seat]=0
    step = book.observe(fact(7201,hp=tuple(forced)),synthetic_hp_zero=True)
    assert step.damage_dealt == step.damage_taken == 0
    scores = [0,0]; scores[1-seat]=1
    step = book.observe(fact(7202,scores=tuple(scores),hp=tuple(forced)),synthetic_hp_zero=True)
    assert step.round_winner == 1-seat and not step.terminated
    assert len(book.rounds)==1 and book.rounds[0]['reason']=='timeout'


@pytest.mark.parametrize('when', [7199,7200])
def test_student_ko_at_or_before_deadline_precedes_forfeit(when):
    book=BO3Accounting(0);book.observe(fact())
    step=book.observe(fact(when,hp=(10000,0)))
    assert not step.request_forfeit and step.reason=='ko' and step.damage_dealt==10000
    # Native score can arrive after the deadline; the KO was already observed.
    step=book.observe(fact(7250,scores=(1,0),hp=(10000,0)))
    assert step.round_winner==0 and not step.terminated


def test_two_timeouts_finish_match_only_on_native_second_score():
    book=BO3Accounting(0);book.observe(fact())
    assert book.observe(fact(7200)).request_forfeit
    book.observe(fact(7201,scores=(0,1),hp=(0,10000)),synthetic_hp_zero=True)
    step=book.observe(fact(7400,round=1,scores=(0,1)))
    assert step.events==('round_started',) and step.damage_taken==0
    assert not book.observe(fact(14599,round=1,scores=(0,1))).request_forfeit
    assert book.observe(fact(14600,round=1,scores=(0,1))).request_forfeit
    step=book.observe(fact(14601,round=1,scores=(0,2),hp=(0,10000)),synthetic_hp_zero=True)
    assert step.terminated and not step.truncated and step.match_winner==1
    assert step.damage_dealt==step.damage_taken==0 and len(book.rounds)==2
    duplicate=book.observe(fact(14601,round=1,scores=(0,2),hp=(0,10000)))
    assert duplicate.terminated and not duplicate.events and len(book.rounds)==2


def test_natural_bo3_does_not_forfeit_at_the_training_round_limit():
    book = BO3Accounting(0, BO3Config(round_limit_frames=None))
    book.observe(fact())
    assert not book.observe(fact(7200)).request_forfeit
    assert book.observe(fact(8500,hp=(7000,0))).reason == 'ko'
    assert book.observe(fact(8501,scores=(1,0),hp=(7000,0))).round_winner == 0


def test_three_round_match_uses_native_continuity_and_refill_not_damage():
    book=BO3Accounting(1);book.observe(fact())
    book.observe(fact(100,hp=(0,7000)))
    step=book.observe(fact(150,round=1,scores=(0,1)))
    assert step.events==('round_finished','round_started') and step.damage_dealt==step.damage_taken==0
    book.observe(fact(200,round=1,scores=(0,1),hp=(3000,0)))
    book.observe(fact(250,round=2,scores=(1,1)))
    book.observe(fact(300,round=2,scores=(1,1),hp=(0,6000)))
    step=book.observe(fact(301,round=2,scores=(1,2),hp=(0,6000)))
    assert step.match_winner==1 and step.terminated and len(book.rounds)==3


@pytest.mark.parametrize('bad', [fact(1,match=2),fact(1,round=2),fact(1,scores=(1,1)),
                                 fact(1,scores=(1,0)),fact(7201,hp=(10000,0))])
def test_unproven_transition_or_late_ko_is_fault_without_mutation(bad):
    book=BO3Accounting(0);book.observe(fact());before=deepcopy(book.__dict__)
    with pytest.raises(ContinuityError):book.observe(bad)
    assert book.__dict__==before


def test_wrong_timeout_winner_does_not_commit_score():
    book=BO3Accounting(0);book.observe(fact());book.observe(fact(7200))
    with pytest.raises(ContinuityError,match='contradicts'):
        book.observe(fact(7201,scores=(1,0),hp=(0,10000)),synthetic_hp_zero=True)
    assert book.scores==(0,0) and not book.rounds


def test_round_telemetry_uses_pre_forfeit_hp_and_excludes_native_refill():
    book = BO3Accounting(0, BO3Config(round_limit_frames=10))
    book.observe(fact())
    assert book.observe(fact(10, hp=(6500, 1))).request_forfeit
    book.observe(fact(10, hp=(0, 1)), synthetic_hp_zero=True)
    book.observe(fact(11, round=1, scores=(0, 1), hp=(0, 1)))
    book.observe(fact(20, round=1, scores=(0, 1)))
    book.observe(fact(24, round=1, scores=(0, 1), hp=(8000, 0)))
    book.observe(fact(25, round=2, scores=(1, 1), hp=(8000, 0)))
    first, second = book.rounds
    assert first['hp_at_settlement'] == (6500, 1) and first['winner'] == 1
    assert (first['duration_frames'], first['damage_dealt'], first['damage_taken']) == (10, 9999, 3500)
    assert (second['start_frame'], second['duration_frames'], second['damage_dealt'], second['damage_taken']) == (20, 4, 10000, 2000)


def test_ipc_fault_is_truncation_not_loss_or_forfeit():
    book=BO3Accounting(0);book.observe(fact());book.observe(fact(7000))
    step=book.interrupt('IPC timeout, no native result available')
    assert step.truncated and not step.terminated and not step.request_forfeit
    assert step.match_winner is None and step.scores==(0,0) and not book.rounds
    with pytest.raises(ContinuityError):book.observe(fact(7001))


def test_leaving_battle_without_native_result_is_not_loss():
    book=BO3Accounting(0);book.observe(fact())
    step=book.observe(fact(20,phase='disconnected'))
    assert step.truncated and step.scores==(0,0) and step.match_winner is None


def test_double_ko_waits_for_native_single_winner_without_inventing_result():
    book=BO3Accounting(0);book.observe(fact())
    step=book.observe(fact(7200,hp=(0,0)))
    assert step.reason=='double_ko' and not step.request_forfeit and not book.rounds
    step=book.observe(fact(7201,scores=(0,1),hp=(0,0)))
    assert step.round_winner==1 and not step.terminated


@pytest.mark.parametrize('allow_terminal_double_ko', [False, True])
def test_atomic_terminal_double_ko_preserves_native_score_and_has_no_round_winner(allow_terminal_double_ko):
    book = BO3Accounting(0, BO3Config(round_limit_frames=None,
                                      allow_terminal_double_ko=allow_terminal_double_ko))
    reward = BO3ResultReward(0, BO3ResultRewardConfig(-1000, 10000, -10000, 10000))
    for state in (fact(), fact(10, hp=(0, 500)), fact(11, round=1, hp=(0, 500), scores=(0, 1)),
                  fact(300, round=1, scores=(0, 1)), fact(20920, round=1, scores=(0, 1), hp=(357, 281))):
        reward.step(book.observe(state))
    final = fact(20921, round=2, scores=(1, 2), hp=(0, 0))
    if not allow_terminal_double_ko:
        with pytest.raises(ContinuityError, match='Non-single native score change'):
            book.observe(final)
        assert book.scores == (0, 1)
        return

    result = book.observe(final)
    assert result.terminated and result.match_winner == 1 and result.round_winner is None
    assert result.scores == (1, 2) and result.reason == 'double_ko'
    assert (result.damage_dealt, result.damage_taken) == (281, 357)
    assert book.rounds[-1]['winner'] is None and book.rounds[-1]['scores'] == (1, 2)
    assert reward.step(result).reward == -1
    assert reward.step(book.observe(final)).reward == 0


def test_terminal_double_ko_opt_in_does_not_accept_a_nonterminal_dual_score():
    book = BO3Accounting(0, BO3Config(round_limit_frames=None, allow_terminal_double_ko=True))
    book.observe(fact())
    with pytest.raises(ContinuityError, match='Non-single native score change'):
        book.observe(fact(1, round=1, scores=(1, 1), hp=(0, 0)))


def test_synthetic_zero_without_timeout_is_rejected():
    book=BO3Accounting(0);book.observe(fact())
    with pytest.raises(ContinuityError):book.observe(fact(5,hp=(0,10000)),synthetic_hp_zero=True)
    assert book.scores==(0,0)


def test_fresh_match_config_and_passive_contract():
    assert BO3Config().round_limit_frames==7200
    with pytest.raises(ValueError):BO3Config(wins_required=3)
    with pytest.raises(ValueError):BO3Config(round_limit_frames=True)
    with pytest.raises(ContinuityError):BO3Accounting(0).observe(fact(100))
    contract=passive_opponent_contract()
    assert contract['profile']=='evasive_keepaway' and not contract['attack_keys']
    assert contract['student_seats']==[0,1] and contract['round_limit_frames']==7200
