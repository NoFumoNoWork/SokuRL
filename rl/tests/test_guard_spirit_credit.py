import pytest
import numpy as np
import torch
from gymnasium import spaces

from soku_rl.rl.guard_spirit_credit import GuardSpiritCredit, GuardContactCredit
from soku_rl.rl.frame_decisions import DurationRolloutBuffer, duration_advantages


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


def contact_step(ledger, frame, events=(), *, spirit=600, maximum=800,
                 opponent_action=152, terminal=False):
    return ledger.step(frame=frame, spirit=spirit, maximum=maximum, action=301,
                       opponent_action=opponent_action, events=events,
                       learner_seat=0, terminal=terminal)


def test_contact_gap_schedule_is_cumulative_not_three_full_charges():
    ledger = GuardContactCredit()
    contact_step(ledger, 0, spirit=800)
    assert contact_step(ledger, 10, [block(800, 600)])[0] == pytest.approx(.0025)
    assert contact_step(ledger, 84)[0] == 0
    assert contact_step(ledger, 85)[0] == pytest.approx(-.00125)
    assert contact_step(ledger, 99)[0] == 0
    assert contact_step(ledger, 100)[0] == pytest.approx(-.00125)
    assert contact_step(ledger, 129)[0] == 0
    assert contact_step(ledger, 130)[0] == pytest.approx(-.0005)
    _, summary = contact_step(ledger, 131, terminal=True)
    assert summary['closed_contact_gaps'] == 1
    assert summary['reward_total'] == pytest.approx(-.0005)


def test_contact_resumption_keeps_campaign_and_crush_refunds_all_withheld():
    ledger = GuardContactCredit()
    contact_step(ledger, 0, spirit=800)
    contact_step(ledger, 10, [block(800, 600)])
    assert contact_step(ledger, 85)[0] == pytest.approx(-.00125)
    assert contact_step(ledger, 100)[0] == pytest.approx(-.00125)
    # A second blocked hit, even without further spirit damage, resets the clock.
    assert contact_step(ledger, 110, [block(600, 600)])[0] == 0
    assert contact_step(ledger, 184)[0] == 0
    assert contact_step(ledger, 200, [block(600, 65496)], maximum=600,
                        opponent_action=143)[0] == pytest.approx(.06)
    _, summary = contact_step(ledger, 201, maximum=600, terminal=True)
    assert summary['guard_crushes'] == 1
    assert summary['crush_refund'] == pytest.approx(.0025)
    assert summary['reward_total'] == pytest.approx(.06)


def test_opponent_self_spend_or_recovery_does_not_move_contact_clock():
    ledger = GuardContactCredit()
    contact_step(ledger, 0, spirit=800)
    contact_step(ledger, 10, [block(800, 600)])
    assert contact_step(ledger, 70, spirit=300)[0] == 0
    assert contact_step(ledger, 85, spirit=700)[0] == pytest.approx(-.00125)
    # At the exact threshold a confirmed block takes precedence over timeout.
    assert contact_step(ledger, 100, [block(700, 700)], spirit=700)[0] == 0
    assert contact_step(ledger, 174)[0] == 0


def test_contact_credit_requires_strict_native_frame_order():
    ledger = GuardContactCredit()
    contact_step(ledger, 0, spirit=800)
    with pytest.raises(ValueError, match='increasing native round frames'):
        contact_step(ledger, 0)


def test_decision_count_gae_reduces_but_does_not_eliminate_delayed_credit():
    rewards = np.zeros((31, 1), np.float64)
    rewards[0, 0] = 1.
    rewards[19, 0] = -.5
    rewards[23, 0] = -.5
    rewards[30, 0] = -.2
    values = np.zeros_like(rewards)
    starts = np.zeros_like(rewards)
    durations = np.full_like(rewards, 4, dtype=np.int64)
    native, _ = duration_advantages(rewards, values, starts, durations,
                                    np.zeros(1), np.ones(1), 1., .99)
    decision, _ = duration_advantages(rewards, values, starts, durations,
                                      np.zeros(1), np.ones(1), 1., .99,
                                      lambda_per_decision=True)
    assert native[0, 0] > .5
    assert 0 < decision[0, 0] < .05

    buffer = DurationRolloutBuffer(31, spaces.Box(-1, 1, (2,), np.float32),
                                   spaces.Discrete(2), n_envs=1, gamma=1., gae_lambda=.99)
    buffer.rewards[:] = rewards
    buffer.values[:] = values
    buffer.episode_starts[:] = starts
    buffer.durations[:] = durations
    buffer.gae_per_decision = True
    buffer.critic_gae_lambda = 1.
    buffer.compute_returns_and_advantage(torch.zeros(1), np.ones(1))
    assert buffer.advantages[0, 0] == pytest.approx(decision[0, 0])
    assert buffer.returns[0, 0] == pytest.approx(-.2)


def test_threshold_attack_credit_and_gap_recovery():
    from soku_rl.rl.guard_spirit_credit import ThresholdGuardCredit
    ledger = ThresholdGuardCredit()

    def tick(spirit, *events, terminal=False):
        return ledger.step(spirit=spirit, maximum=800, action=0, opponent_action=0,
                           events=events, learner_seat=0, terminal=terminal)

    def contact(instance, before, after):
        return dict(block(before, after), attack_instance=instance)

    tick(800)
    assert tick(600, contact(1, 800, 600))[0] == 0
    assert tick(580, contact(2, 600, 580))[0] == 0
    assert tick(579, contact(1, 580, 579))[0] == pytest.approx(.0025)
    assert tick(379, contact(2, 579, 379))[0] == pytest.approx(.0025)
    assert tick(429)[0] == 0  # exactly 50
    assert tick(419, contact(1, 429, 419))[0] == 0  # resets gap, keeps both awards
    assert tick(449)[0] == 0
    assert tick(469, contact(1, 469, 469))[0] == 0  # zero-loss block does not reset
    assert tick(450, contact(1, 470, 450))[0] == pytest.approx(-.005)
    assert tick(510)[0] == 0
    _, summary = tick(510, terminal=True)
    assert summary['qualifying_attacks'] == summary['revoked_awards'] == 2
    assert summary['reward_total'] == 0
