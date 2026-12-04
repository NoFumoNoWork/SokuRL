from types import SimpleNamespace

from gymnasium import spaces
import numpy as np
import pytest
import torch
from torch.distributions import Categorical

from soku_rl.rl.corner_phase_reference import CornerPhaseReference
from soku_rl.rl.response_window_ppo import ResponseBuffer


DEVICES = ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable'))]


class CountingTeacher:
    lstm_hidden_state_shape = (1, 1, 1)

    def __init__(self, sign):
        self.sign = sign

    def get_distribution(self, obs, state, starts):
        h = state[0] * (1 - starts[None, :, None]) + obs[None, :, :1]
        logits = torch.cat([h[0] * self.sign, torch.zeros_like(h[0])], dim=1)
        return SimpleNamespace(distribution=Categorical(logits=logits)), (h, h)


@pytest.mark.parametrize('device', DEVICES)
def test_onset_recurrence_reset_and_retirement(device):
    tasks = {4: SimpleNamespace(phase='setup'), 2: SimpleNamespace(phase='break')}
    raw = SimpleNamespace(slots=[4, 2], world=SimpleNamespace(batch=SimpleNamespace(corner_tasks=tasks)))
    ref = CornerPhaseReference(raw, CountingTeacher(1), CountingTeacher(-1), .1)
    buffer = SimpleNamespace(buffer_size=3, pos=0, n_envs=2)
    ref.model = SimpleNamespace(rollout_buffer=buffer, action_space=spaces.Discrete(2))
    ref._on_rollout_start()

    def step(pos, obs, starts, new_phases):
        buffer.pos = pos
        ref.locals = dict(obs_tensor=torch.tensor(obs, dtype=torch.float32).reshape(-1, 1),
                          episode_starts=torch.tensor(starts, dtype=torch.float32))
        for slot, phase in zip(raw.slots, new_phases, strict=True):
            tasks[slot].phase = phase
        ref._on_step()

    step(0, [1, 2], [1, 1], ['break', 'damage'])
    step(1, [3, 4], [0, 0], ['damage', 'setup'])
    step(2, [5, 6], [0, 1], ['damage', 'break'])
    assert ref.routes.tolist() == [[0, 1, 2], [1, 2, 0]]
    assert ref.sampled == {'setup': 2, 'break': 2, 'damage': 2}
    torch.testing.assert_close(ref.targets[0, 0], torch.zeros(2))
    for lane, position, logit in [(1, 0, 2.), (0, 1, 4.), (1, 1, -6.), (0, 2, -9.)]:
        torch.testing.assert_close(ref.targets[lane, position], torch.tensor([logit, 0.]).softmax(0))

    ref.prepare_loss(device)
    assert ref.targets.device.type == ref.routes.device.type == device
    assert all(t.device.type == 'cpu' for states in ref.history.values() for pair in states.values() for t in pair)
    raw.slots = [2]
    buffer.n_envs = 1
    ref._on_rollout_start()
    assert ref.targets.device.type == ref.routes.device.type == 'cpu'
    step(0, [1], [0], ['break'])
    torch.testing.assert_close(ref.targets[0, 0], torch.tensor([7., 0.]).softmax(0))


@pytest.mark.parametrize('device', DEVICES)
def test_two_stage_full_packed_kl_and_gradient_only_on_eligible_rows(device):
    ref = CornerPhaseReference(None, None, None, .1)
    ref.loss_rows, ref.kl_sum = dict.fromkeys(ref.teachers, 0), dict.fromkeys(ref.teachers, 0.)
    ref.routes = torch.tensor([[1, 2, 1], [2, 0, 1]])
    ref.targets = torch.tensor([[[1., 0.], [.2, .8], [.4, .6]],
                                [[.2, .8], [0., 0.], [1., 0.]]])
    # Nontrivial recurrent ordering plus padding, a forced choice and a
    # single-legal-action sample. Only three rows should contribute a KL.
    ref.prepare_loss(device)
    targets, routes = ref.targets, ref.routes
    ref.prepare_loss(device)
    assert ref.targets is targets and ref.routes is routes
    ids = torch.tensor([5, 1, 3, 2, 4, 0, 0], device=device)
    valid = torch.tensor([1, 1, 1, 1, 1, 1, 0], dtype=torch.bool, device=device)
    actor = valid.clone()
    actor[3] = False
    finite = torch.zeros(7, 2, requires_grad=True, device=device)
    mask = torch.zeros_like(finite, dtype=torch.bool)
    mask[5, 1] = True
    distribution = Categorical(logits=finite.masked_fill(mask, -torch.inf))
    loss = ref.loss(SimpleNamespace(rollout_indices=ids, mask=valid), distribution, actor)
    y = torch.tensor([.2, .8])
    expected = .1 * (torch.tensor(2.).log() + (y * (2 * y).log()).sum())
    assert loss.device.type == device
    torch.testing.assert_close(loss.cpu(), expected)
    loss.backward()
    assert ref.loss_rows == {'break': 1, 'damage': 2}
    expected_grad = torch.zeros(7, 2)
    expected_grad[:3] = torch.tensor([[-.05, .05], [.015, -.015], [.015, -.015]])
    torch.testing.assert_close(finite.grad.cpu(), expected_grad)


def test_rollout_indices_match_actual_shuffled_recurrent_minibatches():
    steps, lanes = 4, 3
    b = ResponseBuffer(steps, spaces.Box(-1, 20, shape=(1,), dtype=np.float32), spaces.Discrete(2),
                       (steps, 1, lanes, 2), 'cpu', n_envs=lanes)
    ids = np.arange(lanes * steps).reshape(lanes, steps).T
    b.observations[:, :, 0] = ids
    b.episode_starts[0] = 1
    b.episode_starts[2, 1] = 1
    b.actor_keep[:] = 1
    b.credit_ready = b.full = b.include_rollout_indices = True
    sampled = []
    for data in b.get(5):
        valid = data.mask.bool()
        rows = data.rollout_indices[valid]
        assert torch.equal(rows, data.observations[valid, 0].long())
        sampled.extend(rows.tolist())
    assert sorted(sampled) == list(range(steps * lanes))
