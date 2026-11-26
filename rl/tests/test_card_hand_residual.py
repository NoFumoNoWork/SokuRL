import numpy as np
import torch
from gymnasium import spaces

from soku_rl.rl.action_state_history_bc import OFFSETS
from soku_rl.rl.card_hand_residual import (
    HAND_START, CardHandResidual, FrozenAction63WithCards, FrozenAction63WithTargetCards, RecurrentCardResidual,
    FrozenAction63WithSharedTargetCards, RecurrentTargetCardResidual, SharedTargetCardResidual,
    confirmed_card_history,
)
from soku_rl.rl.danger_contract import ACTION63_CONTROL_INDEX
from soku_rl.rl.factual_history_ppo import CurrentFeatures1547, FactualHistoryPolicy, policy_kwargs


def test_history_counts_only_confirmed_self_cards_through_the_current_frame():
    records = [dict(frame=3, seat=0, card_id=200), dict(frame=4, seat=1, card_id=202),
               dict(frame=8, seat=0, card_id=200)]
    history = confirmed_card_history(records, seat=0, frames=[0, 3, 4, 8, 9])
    np.testing.assert_array_equal(history[:, :2], [[-1, -1], [200, 0], [200, 1], [200, 0], [200, 1]])
    np.testing.assert_array_equal(history[:, 2 + 200], [0, 1, 1, 2, 2])
    assert not history[:, 2 + 202].any()


def test_card_head_update_cannot_change_ordinary_conditional_distribution():
    torch.set_num_threads(1)
    kwargs = dict(policy_kwargs(), features_extractor_class=CurrentFeatures1547)
    source = FactualHistoryPolicy(spaces.Box(-np.inf, np.inf, (1547,), np.float32),
                                  spaces.Discrete(63), lambda _: 0.001, **kwargs)
    head = CardHandResidual()
    policy = FrozenAction63WithCards(source, head)
    opt = torch.optim.Adam(head.parameters(), lr=0.01)
    observations = torch.zeros(3, 1547)
    observations[:, -len(OFFSETS)] = 1
    observations[:, ACTION63_CONTROL_INDEX] = torch.tensor([0, 1, 63]) / 65
    original = observations.clone()
    original[:, ACTION63_CONTROL_INDEX] = torch.tensor([0, 1, 63]) / 63
    used = torch.from_numpy(confirmed_card_history([], seat=0, frames=[0, 4, 8]))
    state = tuple(torch.zeros(source.lstm_hidden_state_shape) for _ in range(2))
    starts = torch.tensor([1., 0., 0.])
    prior, _ = source.get_distribution(original, state, starts)
    before, _ = policy.get_distribution(observations, state, starts, used)
    loss = -before.distribution.logits[0, 64]
    loss.backward()
    opt.step()
    assert all(p.grad is None for p in source.parameters())
    after, _ = policy.get_distribution(observations, state, starts, used)
    assert after.distribution.probs[0, 64] > before.distribution.probs[0, 64]
    ordinary = after.distribution.probs[:, :63]
    torch.testing.assert_close(ordinary / ordinary.sum(1, keepdim=True), prior.distribution.probs)


def test_target_card_head_warm_starts_and_distinguishes_visible_slots():
    torch.set_num_threads(1)
    kwargs = dict(policy_kwargs(), features_extractor_class=CurrentFeatures1547)
    base = FactualHistoryPolicy(spaces.Box(-np.inf, np.inf, (1547,), np.float32),
                                spaces.Discrete(63), lambda _: 0.001, **kwargs)
    original = RecurrentCardResidual(base).eval()
    model = RecurrentTargetCardResidual(base).eval()
    model.load_card_bc(original.state_dict())
    x = torch.zeros(2, 1547)
    x[:, -len(OFFSETS)] = 1
    x[:, HAND_START:HAND_START + 10] = torch.tensor([
        [100, 1, 202, 5, -1, 0, -1, 0, -1, 0],
        [-1, 0, -1, 0, -1, 0, -1, 0, -1, 0],
    ])
    used = torch.from_numpy(confirmed_card_history([], seat=0, frames=[0, 4]))
    old_scores, old_state = original(x, used)
    scores, state = model(x, used)
    assert scores.shape == (2, 2, 5)
    assert torch.isneginf(scores[0, :, 2:]).all() and torch.isneginf(scores[1]).all()
    assert torch.isfinite(scores[0, :, :2]).all()  # Unaffordable cards still have a training score.
    torch.testing.assert_close(scores[0].logsumexp(dim=-1), old_scores[0])
    assert scores[0, 1, 0] > scores[0, 1, 1]
    for updated, old in zip(state, old_state, strict=True):
        torch.testing.assert_close(updated, old)
    policy = FrozenAction63WithTargetCards(base, model)
    recurrent = tuple(torch.zeros(base.lstm_hidden_state_shape) for _ in range(2))
    joint, _ = policy.get_distribution(x[:1], (recurrent, None), torch.ones(1), used[:1])
    packed = joint.distribution.probs.reshape(68, 6)
    assert (packed[:, 3:] == 0).all() and (packed[65:] == 0).all()
    assert packed[64, :3].sum() > 0  # Visible non-selected slot can be rejected by the executor.
    plain, _ = base.get_distribution(x[:1], recurrent, torch.ones(1))
    ordinary = packed[:63].sum(1)
    torch.testing.assert_close(ordinary / ordinary.sum(), plain.distribution.probs[0])


def test_shared_card_update_preserves_actor_state_and_conditional_actions():
    torch.set_num_threads(1)
    kwargs = dict(policy_kwargs(), features_extractor_class=CurrentFeatures1547)
    source = FactualHistoryPolicy(spaces.Box(-np.inf, np.inf, (1547,), np.float32),
                                 spaces.Discrete(63), lambda _: 0.001, **kwargs)
    head = SharedTargetCardResidual()
    model = FrozenAction63WithSharedTargetCards(source, head)
    optimizer = torch.optim.Adam(head.parameters(), lr=0.01)
    obs = torch.zeros(2, 1547)
    obs[:, -len(OFFSETS)] = 1
    obs[:, HAND_START:HAND_START+10] = torch.tensor([100, 1, 202, 2, -1, 0, -1, 0, -1, 0])
    used = torch.from_numpy(confirmed_card_history([], seat=0, frames=[0, 4]))
    start = tuple(torch.zeros(source.lstm_hidden_state_shape) for _ in range(2))
    resets = torch.tensor([1., 0.])
    with torch.no_grad():
        ordinary, original_state = source.get_distribution(obs, start, resets)
    before, _ = model.get_distribution(obs, start, resets, used)
    cast_selected = 63 * 6
    (-before.distribution.logits[0, cast_selected]).backward()
    optimizer.step()
    after, resulting_state = model.get_distribution(obs, start, resets, used)
    assert after.distribution.probs[0, cast_selected] > before.distribution.probs[0, cast_selected]
    assert all(parameter.grad is None for parameter in source.parameters())
    for expected, actual in zip(original_state, resulting_state, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    probs = after.distribution.probs.reshape(2, 68, 6)[:, :63].sum(dim=-1)
    torch.testing.assert_close(probs / probs.sum(dim=1, keepdim=True), ordinary.distribution.probs)
