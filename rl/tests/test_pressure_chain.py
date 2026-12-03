from types import SimpleNamespace

import pytest

from soku_rl.rl.pressure_chain import PressureChain
from test_corner_break_task import block, hit


def raw(spirit, seat=0, cap=1000, action=0):
    defender = SimpleNamespace(spirit=spirit, maxSpirit=cap, actionId=action)
    return SimpleNamespace(p1=defender if seat else None, p2=None if seat else defender)


@pytest.mark.parametrize('seat', [0, 1])
def test_cumulative_loss_and_zero_loss_contact_do_not_hide_gap(seat):
    chain = PressureChain(seat)
    chain.prime(raw(1000, seat))
    assert chain.observe(raw(750, seat), [block(1000, 880, seat), block(880, 750, seat, attack=2)], True) == 0
    previous = chain.trace
    assert chain.observe(raw(780, seat), [block(780, 780, seat, attack=3)], True) == 0
    assert chain.trace == []
    assert previous == [dict(kind='loss', instance=1, loss=120), dict(kind='loss', instance=2, loss=130)]
    assert chain.observe(raw(800, seat), [], True) == 0
    assert chain.observe(raw(601, seat), [block(801, 601, seat, attack=4)], True) == -.0025
    assert chain.trace == [dict(kind='gap', reward=-.0025), dict(kind='loss', instance=4, loss=200)]
    assert chain.observe(raw(652, seat), [], True) == 0
    assert chain.trace == [dict(kind='gap', reward=0.)]
    assert chain.observe(raw(900, seat), [], True) == 0
    assert chain.trace == []
    audit = chain.summary()
    assert audit['confirmed_block_contacts'] == 4
    assert audit['confirmed_block_spirit'] == 450
    assert audit['pressure_gaps'] == 2
    assert audit['revoked_awards'] == 1
    assert audit['reward_total'] == -.0025


def test_two_large_attacks_one_failed_chain_and_positive_loss_resets_recovery():
    chain = PressureChain(0)
    chain.prime(raw(1000))
    assert chain.observe(raw(770), [block(1000, 770)], True) == 0
    assert chain.observe(raw(590), [block(820, 590, attack=2)], True) == 0
    assert chain.observe(raw(640), [], True) == 0
    assert chain.observe(raw(641), [], True) == -.0025
    assert chain.summary()['revoked_awards'] == 1


@pytest.mark.parametrize('post', [800, 65516, -20])
def test_crush_with_same_frame_hit_pays_once_and_caps_loss(post):
    chain = PressureChain(0)
    chain.prime(raw(400))
    events = [block(400, 190), block(190, post, attack=2), hit(7900, 7400, 1, action=143)]
    assert chain.observe(raw(800, cap=800, action=71), events, True) == .05
    assert chain.trace == [dict(kind='loss', instance=1, loss=210),
                           dict(kind='loss', instance=2, loss=190), dict(kind='break', reward=.05)]
    assert chain.observe(raw(800, cap=800), [], True) == 0
    audit = chain.summary()
    assert audit['guard_crushes'] == 1 and audit['pressure_hits'] == 0
    assert audit['confirmed_block_spirit'] == 400
    assert audit['vested_awards'] == 1
    assert audit['reward_total'] == .05


def test_same_frame_gap_before_crush_keeps_both_outcomes_ordered():
    chain = PressureChain(0)
    chain.prime(raw(350))
    chain.observe(raw(100), [block(350, 100)], True)
    reward = chain.observe(raw(800, cap=800, action=143), [block(151, 800, attack=None)], True)
    assert reward == pytest.approx(.05 - .0025)
    assert chain.trace == [dict(kind='gap', reward=-.0025), dict(kind='loss', instance=None, loss=151),
                           dict(kind='break', reward=.05)]
    assert chain.summary()['reward_total'] == reward


@pytest.mark.parametrize('kind', ['HIT', 'ARMOR'])
def test_only_real_outgoing_damage_ends_pressure_without_penalty(kind):
    chain = PressureChain(1)
    chain.prime(raw(1000, 1))
    chain.observe(raw(700, 1), [block(1000, 700, 1)], True)
    events = [hit(500, 400, 1, action=0), hit(500, 500, 1, action=0, seat=1)]
    assert chain.observe(raw(750, 1), events, True) == 0
    assert chain.trace == []
    damage = dict(hit(500, 400, 1, action=0, seat=1), hit_or_block=kind)
    assert chain.observe(raw(850, 1), [damage, damage], True) == 0
    assert chain.trace == [dict(kind='hit', reward=0.)]
    assert chain.summary()['pressure_hits'] == 1
    assert chain.summary()['reward_total'] == 0


def test_nonpassive_and_round_boundaries_never_pay_unfinished_chains():
    chain = PressureChain(0)
    assert chain.observe(raw(800), [block(1000, 800)], False) == 0
    assert chain.trace == []
    assert chain.observe(raw(500), [block(800, 500)], True) == 0
    assert chain.summary()['outstanding_awards'] == 1
    assert chain.summary()['reward_total'] == 0
    chain.prime(raw(1000))
    assert chain.trace == [] and chain.summary()['pending_spirit'] == 0
    assert chain.observe(raw(1000), [], True) == 0
    assert chain.summary()['confirmed_block_spirit'] == 300
    with pytest.raises(ValueError, match='combat event stream'):
        chain.observe(raw(1000), None, True)
