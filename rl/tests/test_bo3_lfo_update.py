"""Bounded CPU synthetic proof with the real1547/65 policy; no native games."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from soku_rl.rl.bo3_lfo_update import update_card_actor, _replay
from soku_rl.rl.source_training import tree_equal
from test_factual65_policy import policy
from test_grounded_ppo import observations


def batch(labels=(63, 64)):
    return dict(prefixes=[observations(5+i) for i in range(len(labels))],
                labels=list(labels), accepted=[True]*len(labels),
                legal_masks=np.ones((len(labels), 65), bool),
                receipt=dict(schema='bo3_lfo_calibration_receipt_v1',
                             provenance='synthetic-test-only', supported_labels=[63, 64],
                             audited_negative_labels=[]))


def test_actual_policy_sgd_improves_nll_only_card_rows_change():
    torch.manual_seed(71)
    p = policy()
    # Nonempty old Adam moments and gradients must be preserved exactly.
    sum(v.square().sum() for v in p.parameters()).backward()
    p.optimizer.step()
    state = deepcopy(p.state_dict())
    adam = deepcopy(p.optimizer.state_dict())
    grads = {name: None if v.grad is None else v.grad.clone() for name,v in p.named_parameters()}
    p.train()
    result = update_card_actor(p, batch(), learning_rate=.05)
    assert result['after_nll'] < result['before_nll']
    assert result['after_probability'] > result['before_probability']
    assert 0 < result['applied_gradient_norm'] <= 1.000001
    assert result['update_norm'] > 0 and result['accepted_samples'] == 2
    assert p.training and tree_equal(adam, p.optimizer.state_dict())
    for name, value in p.state_dict().items():
        if name in ('action_net.weight', 'action_net.bias'):
            assert torch.equal(value[:63], state[name][:63])
            assert not torch.equal(value[63:], state[name][63:])
        else:
            assert torch.equal(value, state[name]), name
    for name,v in p.named_parameters():
        assert (v.grad is None and grads[name] is None) or torch.equal(v.grad, grads[name])
    print('Synthetic card-head SGD:', result)


def test_burnin_matches_full_policy_replay_across_chunk_boundary():
    torch.manual_seed(9)
    p = policy(); p.eval()
    x = observations(259)
    samples = [(x, 63, np.ones(65, bool))]
    _, logits, _ = _replay(p, samples)
    with torch.no_grad():
        states = tuple(torch.zeros(1,1,256) for _ in range(2))
        starts = torch.zeros(len(x)); starts[0] = 1
        dist, _ = p.get_distribution(torch.from_numpy(x), states, starts)
        torch.testing.assert_close(logits, dist.distribution.logits[-1:])
        tail, _ = p.get_distribution(torch.from_numpy(x[-1:]), states, torch.ones(1))
        assert not torch.allclose(logits, tail.distribution.logits, atol=1e-6)
    # A new sample starts from its own zero state, never the previous sample.
    _, twice, _ = _replay(p, samples+samples)
    torch.testing.assert_close(twice[0], twice[1])


@pytest.mark.parametrize('label', ['not_E', 'not_F'])
def test_audited_supported_negative_uses_complement_not_old_action(label):
    p = policy(); b = batch((label,))
    with pytest.raises(ValueError, match='support'):
        update_card_actor(p, b, learning_rate=.01)
    b['receipt']['supported_labels'].append(label)
    with pytest.raises(ValueError, match='audit'):
        update_card_actor(p, b, learning_rate=.01)
    b['receipt']['audited_negative_labels'].append(label)
    result = update_card_actor(p, b, learning_rate=.05)
    assert result['after_nll'] < result['before_nll']
    assert result['after_probability'] > result['before_probability']


def test_rejected_unknown_never_trains_as_negative():
    torch.manual_seed(10); p = policy()
    b = batch((63, -1)); b['accepted'][1] = False
    # Rejected rows need not contain a trainable prefix.
    b['prefixes'][1] = None
    result = update_card_actor(p, b, learning_rate=.01)
    assert result['accepted_samples'] == 1
    b['accepted'][0] = False
    before = deepcopy(p.state_dict())
    with pytest.raises(ValueError, match='No accepted'):
        update_card_actor(p, b, learning_rate=.01)
    assert tree_equal(before, p.state_dict())


@pytest.mark.parametrize('failure', ['future', 'executor', 'nonfinite', 'mask', 'unknown'])
def test_invalid_boundary_or_illegal_supervision_fails_without_mutation(failure):
    p = policy(); b = batch((63,)); before = deepcopy(p.state_dict())
    if failure == 'future': b['teacher_future'] = observations(2)
    if failure == 'executor': b['prefixes'][0][0,299] = 1
    if failure == 'nonfinite': b['prefixes'][0][0,8] = np.nan
    if failure == 'mask': b['legal_masks'][0,63] = False
    if failure == 'unknown': b['labels'][0] = -1
    with pytest.raises(ValueError):
        update_card_actor(p, b, learning_rate=.01)
    assert tree_equal(before, p.state_dict())


def test_legal_mask_probability_is_real_and_other_actions_not_fallback():
    p = policy(); b = batch((64,))
    b['legal_masks'][:] = False
    b['legal_masks'][0,[63,64]] = True
    result = update_card_actor(p, b, learning_rate=.01)
    assert result['after_probability'] > result['before_probability']
    p.eval()
    _, logits, mask = _replay(p, [(b['prefixes'][0],64,b['legal_masks'][0])])
    actual = logits.masked_fill(~mask,-torch.inf).softmax(-1)[0,64].item()
    assert result['after_probability'] == pytest.approx(actual)
