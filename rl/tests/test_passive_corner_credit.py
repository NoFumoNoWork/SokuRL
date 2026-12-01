import pytest

from soku_rl.rl.bo3_training_env import BO3FrameAccounting
from soku_rl.rl.passive_corner_credit import available_spirit, in_corner_range
from test_bo3_training_env import facts
from test_corner_break_task import block, hit


def frame(book, number, *, loc=100, gap=160, back=True, passive=True, spirit=1000,
          maximum=1000, action=0, events=(), hp=10000, **kwargs):
    pair = [10000, 10000]
    pair[1-book.seat] = hp
    status, raw = facts(number, hp=pair, **kwargs)
    own, enemy = (raw.p1, raw.p2) if book.seat == 0 else (raw.p2, raw.p1)
    facing = 1 if loc < 640 else -1
    enemy.x, own.x = loc, loc + facing * gap
    enemy.facing = facing
    enemy.input.horizontalAxis = -3 * facing if back else facing
    enemy.spirit, enemy.maxSpirit, enemy.actionId = spirit, maximum, action
    return book.observe(status, raw, passive_control=passive, combat_events=events)


@pytest.mark.parametrize('seat,loc', [(0, 100), (0, 1180), (1, 100), (1, 1180)])
def test_natural_corner_gate_and_off_gate_recovery(seat, loc):
    book = BO3FrameAccounting(seat, passive_corner_break_credit=True)
    def tick(n, **kw):
        return frame(book, n, loc=loc, **kw)[2]['passive_corner_credit']
    tick(0, passive=False)
    assert tick(1, passive=False, spirit=780, events=[block(1000, 780, seat)]) == 0
    assert tick(2, gap=161, spirit=560, events=[block(780, 560, seat)]) == 0
    assert tick(3, back=False, spirit=340, events=[block(560, 340, seat)]) == 0
    assert tick(4, spirit=350) == 0
    assert tick(5, spirit=150, events=[block(350, 150, seat, attack=2)]) == 0
    assert tick(6, spirit=149, events=[block(150, 149, seat, attack=2)]) == pytest.approx(.0025)
    assert tick(7, spirit=90, events=[block(149, 90, seat, attack=2)]) == 0
    assert tick(8, gap=161, spirit=140) == 0
    assert tick(9, gap=161, spirit=129, events=[block(141, 129, seat, attack=3)]) == pytest.approx(-.0025)
    audit = book.passive_corner.summary()
    assert audit['qualifying_attacks'] == audit['revoked_awards'] == 1
    assert audit['reward_total'] == 0
    assert audit['passive_frames'] == 8 and audit['gate_frames'] == 4
    assert not in_corner_range(261, 101) and not in_corner_range(1019, 1179)


def test_genuine_crush_and_same_frame_hit_vest_credit_and_keep_normal_hp_reward():
    book = BO3FrameAccounting(0, passive_corner_break_credit=True)
    frame(book, 0)
    frame(book, 1, spirit=750, events=[block(1000, 750)])
    breaking = block(200, 800, hp_after=7900)
    first_hit = hit(7900, 7400, 1, action=143)
    _, reward, parts = frame(book, 2, hp=7400, spirit=800, maximum=800, action=71,
                             events=[breaking, first_hit])
    assert parts['passive_corner_credit'] == pytest.approx(.05)
    assert reward == pytest.approx(.26 + .05)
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


def test_signed_depletion_at_gate_and_off_gate_recovery():
    book = BO3FrameAccounting(0, passive_corner_break_credit=True)
    frame(book, 0, spirit=-20)
    frame(book, 1, spirit=250, passive=False)
    _, reward, _ = frame(book, 2, spirit=-20, events=[block(250, 65516, attack=3)])
    assert reward == pytest.approx(.0025)
    assert frame(book, 3, spirit=50, gap=161)[1] == 0
    assert frame(book, 4, spirit=51, gap=161)[1] == pytest.approx(-.0025)
