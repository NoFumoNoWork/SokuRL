import torch

from soku_rl.rl.card_hand_residual import target_card_distribution
from soku_rl.rl.danger_contract import ACTION63_CHARACTER_INDEX, ACTION63_CONTROL_INDEX, FIGHTER_WIDTH
from soku_rl.rl.slot_oge import SlotGuide


def example():
    guide = SlotGuide(dict(enemy_character=5, native_action_to_commands={'300':[1,2]},
                           contexts=[dict(distance=0,own_air=0,enemy_air=0,counts={'300':10})]))
    x = torch.zeros(2,1547)
    x[:,ACTION63_CHARACTER_INDEX] = 1
    x[:,ACTION63_CHARACTER_INDEX+FIGHTER_WIDTH] = 5
    return guide,x,torch.ones(2,65,dtype=torch.bool)


def test_hint_preserves_card_marginals_and_rare_action_gradient():
    guide,x,mask = example()
    logits = torch.zeros(2,63,requires_grad=True)
    with torch.no_grad():
        logits[:,1] = -8
    ordinary = logits.log_softmax(1)
    cards = torch.zeros(2,2,5,requires_grad=True)
    plain = target_card_distribution(ordinary,cards,mask[:,64:]).distribution.probs.reshape(2,68,6)
    hinted = target_card_distribution(guide.apply(ordinary,x,mask),cards,mask[:,64:]).distribution.probs.reshape(2,68,6)
    torch.testing.assert_close(plain.sum(1),hinted.sum(1))
    torch.testing.assert_close(plain[:,63:],hinted[:,63:])
    assert torch.all(hinted[:,1].sum(1) > plain[:,1].sum(1))
    (-hinted[0,1].sum().log()).backward()
    assert logits.grad[0,1] < -.9
    assert torch.isfinite(cards.grad).all()


def test_retirement_is_shared_by_aliases_and_restores_plain_policy():
    guide,x,mask = example()
    ordinary = torch.randn(2,63).log_softmax(1)
    before = guide.offset(x,mask)
    guide.observe(x.repeat(10,1),torch.ones(20,dtype=torch.long))
    assert guide.offset(x,mask).count_nonzero() == 0
    torch.testing.assert_close(guide.apply(ordinary,x,mask),ordinary)
    restored,_,_ = example()
    restored.load_state_dict(guide.state_dict())
    assert restored.offset(x,mask).count_nonzero() == 0
    assert before[0,1] > 0 and before[0,2] > 0


def test_wrong_opponent_busy_mask_and_disabled_get_no_hint():
    guide,x,mask = example()
    x[0,ACTION63_CHARACTER_INDEX+FIGHTER_WIDTH] = 1
    x[1,ACTION63_CONTROL_INDEX] = 1
    assert guide.offset(x,mask).count_nonzero() == 0
    guide,x,mask = example()
    mask[:,1:3] = False
    assert guide.offset(x,mask).count_nonzero() == 0
    guide.enabled.zero_()
    assert guide.offset(x,torch.ones_like(mask)).count_nonzero() == 0
