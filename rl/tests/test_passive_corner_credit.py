import pytest

from soku_rl.rl.bo3_training_env import BO3FrameAccounting
from soku_rl.rl.passive_corner_credit import available_spirit, in_corner_range
from test_bo3_training_env import facts
from test_corner_break_task import block, hit


def frame(book, number, *, loc=100, gap=160, back=True, passive=True, spirit=1000,
          maximum=1000, action=0, events=(), hp=10000, own_hp=10000, synthetic=False, **kwargs):
    pair = [10000, 10000]
    pair[1-book.seat] = hp
    pair[book.seat] = own_hp
    status, raw = facts(number, hp=pair, **kwargs)
    own, enemy = (raw.p1, raw.p2) if book.seat == 0 else (raw.p2, raw.p1)
    facing = 1 if loc < 640 else -1
    enemy.x, own.x = loc, loc + facing * gap
    enemy.facing = facing
    enemy.input.horizontalAxis = -3 * facing if back else facing
    enemy.spirit, enemy.maxSpirit, enemy.actionId = spirit, maximum, action
    return book.observe(status, raw, passive_control=passive, combat_events=events, synthetic=synthetic)


@pytest.mark.parametrize('seat,loc', [(0, 100), (0, 1180), (1, 100), (1, 1180)])
def test_only_native_passive_blocks_count_and_recovery_penalizes_whole_chain(seat, loc):
    book = BO3FrameAccounting(seat, passive_corner_break_credit=True)
    def tick(n, loc=loc, **kw):
        return frame(book, n, loc=loc, **kw)[2]['passive_corner_credit']
    tick(0, passive=False)
    assert tick(1, passive=False, spirit=780, events=[block(1000, 780, seat)]) == 0
    outside = 101 if loc == 100 else 1179
    assert tick(2, loc=outside, spirit=560, events=[block(780, 560, seat)]) == 0
    assert tick(3, loc=640, back=False, spirit=340, events=[block(560, 340, seat)]) == 0
    assert tick(4, spirit=350) == 0
    assert tick(5, spirit=150, events=[block(350, 150, seat, attack=2)]) == 0
    assert book.passive_corner.summary()['outstanding_awards'] == 1
    assert tick(6, spirit=149, events=[block(150, 149, seat, attack=2)]) == 0
    assert tick(7, spirit=90, events=[block(149, 90, seat, attack=2)]) == 0
    assert tick(8, loc=outside, spirit=140, events=[block(140, 140, seat, attack=3)]) == 0
    assert tick(9, loc=outside, spirit=129, events=[block(141, 129, seat, attack=4)]) == pytest.approx(-.005)
    assert tick(10, spirit=250) == 0
    audit = book.passive_corner.summary()
    assert audit['qualifying_attacks'] == audit['revoked_awards'] == 2
    assert audit['reward_total'] == pytest.approx(-.005)
    assert audit['passive_frames'] == audit['gate_frames'] == 9
    assert not in_corner_range(261, 101) and not in_corner_range(1019, 1179)


@pytest.mark.parametrize('seat,loc', [(0, 100), (0, 1180), (1, 100), (1, 1180)])
@pytest.mark.parametrize('preset', ['passive_corner_break_credit', 'passive_no_chip_visible_hp'])
def test_projectile_credit_follows_defender_across_separation_changes(seat, loc, preset):
    book = BO3FrameAccounting(seat, **{preset: True})
    frame(book, 0, loc=loc)
    for n, (gap, before, after) in enumerate([(220, 1000, 910), (120, 910, 840), (161, 840, 770)], 1):
        event = dict(block(before, after, seat), hp_before=10000)
        _, reward, _ = frame(book, n, loc=loc, gap=gap, spirit=after, events=[event])
        assert reward == 0
    assert book.passive_corner.summary()['confirmed_block_spirit'] == 230
    assert not in_corner_range(loc + (161 if loc == 100 else -161), loc)
    assert frame(book, 4, loc=loc, gap=600, spirit=820)[1] == 0
    assert frame(book, 5, loc=loc, gap=600, spirit=821)[1] == pytest.approx(-.0025)


@pytest.mark.parametrize('gap', [160, 600])
def test_genuine_crush_and_same_frame_hit_vest_credit_and_keep_normal_hp_reward(gap):
    book = BO3FrameAccounting(0, passive_corner_break_credit=True)
    frame(book, 0)
    frame(book, 1, spirit=750, events=[block(1000, 750)])
    breaking = block(200, 800, hp_after=7900)
    first_hit = hit(7900, 7400, 1, action=143)
    _, reward, parts = frame(book, 2, gap=gap, hp=7400, spirit=800, maximum=800, action=71,
                             events=[breaking, first_hit])
    assert parts['passive_corner_credit'] == pytest.approx(.0525)
    assert reward == pytest.approx(.26 + .0525)
    assert frame(book, 3, hp=7400, spirit=750, maximum=800)[1] == 0
    assert frame(book, 4, hp=7400, spirit=800, maximum=800)[1] == 0
    assert frame(book, 5, hp=0, spirit=801, maximum=1000, action=143)[2]['passive_corner_credit'] == 0
    frame(book, 6, hp=0, scores=(1, 0), round=1)
    audit = book.adapter.accounting.rounds[-1]['passive_corner_credit']
    assert (audit['guard_crushes'], audit['vested_awards'], audit['revoked_awards']) == (1, 1, 0)
    assert audit['reward_total'] == pytest.approx(.0525)
    assert book.passive_corner.summary()['reward_total'] == 0


@pytest.mark.parametrize('value,expected', [
    (-32768, 0), (32768, 0), (-20.0, 0), (65516, 0), (-1, 0), (65535, 0),
    (0, 0), (1000, 1000),
])
def test_available_spirit_accepts_signed_or_unsigned_word(value, expected):
    assert available_spirit(value) == expected


@pytest.mark.parametrize('value', [-32769, -20.5, 65536, 1001])
def test_available_spirit_rejects_invalid_value(value):
    with pytest.raises(ValueError):
        available_spirit(value)


def test_signed_depletion_and_recovery():
    book = BO3FrameAccounting(0, passive_corner_break_credit=True)
    frame(book, 0, spirit=-20)
    frame(book, 1, spirit=250, passive=False)
    _, reward, _ = frame(book, 2, spirit=-20, events=[block(250, 65516, attack=3)])
    assert reward == 0
    assert frame(book, 3, spirit=50, loc=101)[1] == 0
    assert frame(book, 4, spirit=51, loc=101)[1] == pytest.approx(-.0025)


@pytest.mark.parametrize('seat', [0, 1])
def test_no_chip_only_deducts_outgoing_native_blocks_after_switch(seat):
    book = BO3FrameAccounting(seat, passive_no_chip_visible_hp=True)
    frame(book, 0)
    def contact(before, after, **kw):
        return dict(block(1000, 1000, seat, hp_after=after), hp_before=before, **kw)

    # The block crossing the damage threshold was still delivered by God AI.
    _, reward, parts = frame(book, 1, hp=5000, passive=False, events=[contact(10000, 5000)])
    assert reward == .5 and parts['passive_block_chip_hp'] == 0
    contacts = [contact(5000, 4900), contact(4900, 4870, kind='BLOCK_HIGH_RESOLUTION'),
                hit(4870, 4570, 1, action=143, seat=seat),
                dict(hit(4570, 4500, 2, action=143, seat=seat), hit_or_block='ARMOR'),
                contact(10000, 9800, attacker_seat=1-seat, defender_seat=seat),
                contact(5000, 4900, kind='ATTACK_ISSUED')]
    _, reward, parts = frame(book, 2, loc=640, hp=4500, own_hp=9800, events=contacts)
    assert parts['signed_net_hp'] == 300
    assert parts['passive_block_chip_hp'] == 130
    assert parts['passive_block_chip_adjustment'] == pytest.approx(-.013)
    assert reward == pytest.approx(.017)
    assert frame(book, 3, hp=4550, own_hp=9900)[1] == pytest.approx(.005)

    win = (1, 0) if seat == 0 else (0, 1)
    frame(book, 4, hp=0, own_hp=9900, scores=win, round=1)
    row, = book.adapter.accounting.rounds
    assert row['signed_net_hp'] == 9900
    assert row['passive_block_chip_hp'] == 130
    assert row['reward'] == pytest.approx(.99 + row['passive_block_chip_adjustment'])
    assert frame(book, 5, scores=win, round=1, events=contacts)[1] == 0
    second_win = tuple(2*n for n in win)
    _, reward, _ = frame(book, 6, hp=0, scores=second_win, final=True, round=2)
    assert reward == 2 and book.adapter.accounting.rounds[1]['passive_block_chip_hp'] == 0


def test_no_chip_preserves_corner_credit_true_hit_and_timeout():
    book = BO3FrameAccounting(0, 10, wins_required=1, passive_no_chip_visible_hp=True)
    frame(book, 0, hp=700)
    block1 = dict(block(1000, 750, hp_after=600), hp_before=700)
    assert frame(book, 1, hp=600, spirit=750, events=[block1])[1] == 0
    assert frame(book, 2, hp=600, spirit=801)[1] == pytest.approx(-.0025)
    crush = dict(block(200, 800, attack=2, hp_after=501), hp_before=600)
    _, reward, parts = frame(book, 3, hp=1, spirit=800, maximum=800, action=71,
                             events=[crush, hit(501, 1, 1, action=143)])
    assert parts['passive_block_chip_hp'] == 99
    assert reward == pytest.approx(.05 + .05)
    assert frame(book, 10, hp=1, events=[dict(crush, hp_before=1, hp_after=1)])[0].request_forfeit
    assert frame(book, 10, hp=1, own_hp=0, synthetic=True, events=[crush])[1] == 0
    _, reward, _ = frame(book, 11, hp=1, own_hp=0, scores=(0, 1), round=1)
    assert reward == -2
    row, = book.adapter.accounting.rounds
    assert (row['passive_block_chip_hp'], row['signed_net_hp']) == (199, 699)
    assert row['reward'] == pytest.approx(-1.9025)


def test_midscreen_break_pays_multiple_entries_once_without_backward_input():
    book = BO3FrameAccounting(0, passive_corner_break_credit=True)
    frame(book, 0)
    attacks = [block(1000, 770), block(770, 540, attack=2)]
    assert frame(book, 1, loc=640, back=False, spirit=540, events=attacks)[1] == 0
    assert frame(book, 2, loc=640, back=False, spirit=590)[1] == 0
    reward = frame(book, 3, loc=640, back=False, spirit=800, maximum=800, action=143,
                   events=[block(100, 800, attack=3)])[1]
    assert reward == pytest.approx(.055)
    assert frame(book, 4, spirit=800, maximum=800)[1] == 0
    summary = book.passive_corner.summary()
    assert summary['vested_awards'] == 2
    assert summary['reward_total'] == pytest.approx(.055)


def test_round_end_without_crush_does_not_pay_or_carry_pending_entries():
    book = BO3FrameAccounting(0, passive_corner_break_credit=True)
    frame(book, 0)
    assert frame(book, 1, spirit=750, events=[block(1000, 750)])[1] == 0
    frame(book, 2, hp=0, spirit=750)
    frame(book, 3, hp=0, scores=(1, 0), round=1)
    audit = book.adapter.accounting.rounds[-1]['passive_corner_credit']
    assert audit['outstanding_awards'] == 1
    assert audit['reward_total'] == audit['provisional_credit'] == 0
    assert book.passive_corner.summary()['outstanding_awards'] == 0
