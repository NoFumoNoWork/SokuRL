import pytest

from soku_rl.rl.guard_spirit_credit import GuardSpiritCredit


def block(frame_spirit_before, frame_spirit_after, *, attacker=0, action=301):
    return dict(kind='BLOCK_HIGH_RESOLUTION', attacker_seat=attacker,
                defender_seat=1-attacker, hit_or_block='BLOCK', source_action=action,
                spirit_before=frame_spirit_before, spirit_after=frame_spirit_after)


def move_623():
    return dict(kind='ACTION_TRANSITION', attacker_seat=0, action_after=520,
                command_combination_before=514, accepted=True)


def test_recovery_and_real_empty_623b_claw_back_only_outstanding_credit():
    ledger = GuardSpiritCredit()
    assert ledger.step(spirit=800, maximum=800, action=0, opponent_action=0,
                       events=[], learner_seat=0)[0] == 0
    gain, _ = ledger.step(spirit=600, maximum=800, action=301, opponent_action=152,
                          events=[block(800, 600)], learner_seat=0)
    assert gain == pytest.approx(.0025)
    step, _ = ledger.step(spirit=600, maximum=800, action=520, opponent_action=152,
                          events=[move_623()], learner_seat=0)
    assert step == 0
    recover, _ = ledger.step(spirit=650, maximum=800, action=520, opponent_action=152,
                             events=[], learner_seat=0)
    assert recover == pytest.approx(-.000625)
    whiff, _ = ledger.step(spirit=650, maximum=800, action=0, opponent_action=0,
                           events=[], learner_seat=0)
    assert whiff == pytest.approx(-.001875)
    final, summary = ledger.step(spirit=650, maximum=800, action=0, opponent_action=0,
                                 events=[], learner_seat=0, terminal=True)
    assert final == 0
    assert summary['empty_623b'] == 1
    assert summary['reward_total'] == pytest.approx(0)


def test_crush_settles_credit_without_refill_debit_and_awards_bonus():
    ledger = GuardSpiritCredit()
    ledger.step(spirit=800, maximum=800, action=0, opponent_action=0, events=[], learner_seat=0)
    first, _ = ledger.step(spirit=600, maximum=800, action=301, opponent_action=152,
                           events=[block(800, 600)], learner_seat=0)
    second, _ = ledger.step(spirit=600, maximum=600, action=301, opponent_action=143,
                            events=[block(600, 65496)], learner_seat=0)
    last, summary = ledger.step(spirit=600, maximum=600, action=301, opponent_action=143,
                                events=[], learner_seat=0, terminal=True)
    assert first == pytest.approx(.0025)
    assert second == pytest.approx(.0575)
    assert last == 0
    assert summary['guard_crushes'] == 1
    assert summary['settled_credit'] == pytest.approx(.01)
    assert summary['guard_crush_bonus'] == pytest.approx(.05)


def test_autonomous_spend_and_card_origin_520_do_not_earn_or_cancel():
    ledger = GuardSpiritCredit()
    ledger.step(spirit=800, maximum=800, action=0, opponent_action=0, events=[], learner_seat=0)
    earned, _ = ledger.step(spirit=600, maximum=800, action=301, opponent_action=152,
                            events=[block(800, 600)], learner_seat=0)
    own_spend, _ = ledger.step(spirit=450, maximum=800, action=520, opponent_action=152,
                               events=[dict(move_623(), command_combination_before=0)], learner_seat=0)
    end, _ = ledger.step(spirit=450, maximum=800, action=0, opponent_action=0,
                         events=[], learner_seat=0)
    assert earned == pytest.approx(.0025)
    assert own_spend == end == 0
    _, summary = ledger.step(spirit=450, maximum=800, action=0, opponent_action=0,
                             events=[], learner_seat=0, terminal=True)
    assert summary['empty_623b'] == 0
    assert summary['reward_total'] == pytest.approx(0)


def test_other_attacker_block_does_not_earn():
    ledger = GuardSpiritCredit()
    ledger.step(spirit=800, maximum=800, action=0, opponent_action=0, events=[], learner_seat=0)
    reward, _ = ledger.step(spirit=700, maximum=800, action=0, opponent_action=0,
                            events=[block(800, 700, attacker=1)], learner_seat=0)
    assert reward == 0
