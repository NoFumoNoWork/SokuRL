from gymnasium import spaces
import pytest
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy
import torch

from soku_rl.rl.b2ppo_sequences import fused_sequences


def _policy(device='cpu'):
    return RecurrentActorCriticPolicy(
        spaces.Box(-1., 1., shape=(5,)), spaces.Discrete(3), lambda _: 0.,
        lstm_hidden_size=8, n_lstm_layers=2, net_arch=[], ortho_init=False,
    ).to(device)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
@pytest.mark.parametrize('reset', ['first', 'none', 'interior'])
def test_fused_outputs_states_and_gradients_match_sb3(device, reset):
    torch.manual_seed(17)
    policy = _policy(device)
    lstm = policy.lstm_actor
    # Three padded sequences of length six with nonzero input memories.
    x = torch.randn(18, 5, device=device, requires_grad=True)
    state = tuple(torch.randn(2, 3, 8, device=device, requires_grad=True) for _ in range(2))
    starts = torch.zeros(3, 6, device=device)
    if reset != 'none':
        starts[::2, 0] = 1
    if reset == 'interior':
        starts[1, 3] = 1
    calls = []

    def run():
        calls.clear()
        out, (h, c) = policy._process_sequence(x, state, starts.flatten(), lstm)
        loss = out.square().sum() + h.sum() - c.sum()
        grads = torch.autograd.grad(loss, (x, *state, *lstm.parameters()))
        return out, h, c, *grads

    with lstm.register_forward_hook(lambda module, args, result: calls.append(args[0].shape[0])):
        expected = run()
        assert calls == ([6] if reset == 'none' else [1] * 6)
        with fused_sequences(policy):
            actual = run()
        assert calls == ([1] * 6 if reset == 'interior' else [6])
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)
    if reset == 'first':
        for grad in actual[4:6]:
            assert not grad[:, ::2].count_nonzero()
            assert grad[:, 1].count_nonzero()


def test_sequence_override_is_local_and_restored_after_failure():
    learner, actor = _policy(), _policy()
    original = learner._process_sequence
    with pytest.raises(RuntimeError, match='update failed'), fused_sequences(learner):
        assert actor._process_sequence is original
        assert learner._process_sequence is not original
        raise RuntimeError('update failed')
    assert learner._process_sequence is original
    assert '_process_sequence' not in vars(learner)
