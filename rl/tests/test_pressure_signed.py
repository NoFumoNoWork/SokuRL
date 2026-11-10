import pytest
from soku_rl.rl.pressure_signed import SignedPressureLedger, signed_spirit
from soku_rl.rl.pressure_curriculum import PressureLedger


def test_signed_boundary_and_no_extra_reward():
    assert signed_spirit(65496) == -40
    ledger = SignedPressureLedger(.2)
    a, _ = ledger.step(18, 65496, False, 1, 150, 150, [], 0)
    b, _ = ledger.step(65496, 800, False, 2, 150, 143, [], 0, 1000, 800)
    c, result = ledger.step(800, 800, True, 3, 143, 143, [], 0, 800, 800)
    assert a == pytest.approx(.0036)
    assert b == pytest.approx(0.)
    assert a+b+c == pytest.approx(-.1964)
    assert result['negative_spirit_frames'] == 1
    assert result['minimum_signed_spirit'] == -40
    assert result['guard_crush_entries'] == 1
    assert result['telescope_error'] < 1e-8


def test_normal_domain_exactly_unchanged():
    old, new = PressureLedger(.2), SignedPressureLedger(.2)
    for frame, (a,b,end,ma,mb) in enumerate([(1000,18,False,1000,1000),
                                           (18,800,False,1000,800),
                                           (800,900,True,800,1000)],1):
        x,_ = old.step(a,b,end,frame,0,0,[],0,ma,mb)
        y,_ = new.step(a,b,end,frame,0,0,[],0,ma,mb)
        assert x == y


@pytest.mark.parametrize('value',[1001,32767,65536,-1,float('nan'),1.2])
def test_invalid_positive_transport_rejected(value):
    with pytest.raises(ValueError): signed_spirit(value)
