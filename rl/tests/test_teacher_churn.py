from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.distributions import Categorical

from soku_rl.rl.response_window_ppo import ResponsePPO
from soku_rl.rl.teacher_churn import (
    TeacherChurnBatch, TeacherChurnConfig, sample_teacher_churn,
)
from test_response_window_ppo import ROOT, SOURCE, fill


class SharedActor(nn.Module):
    """The same 5B weight influences both near and middle range."""

    def __init__(self):
        super().__init__()
        self.shared = nn.Parameter(torch.tensor(0.))
        self.device = torch.device("cpu")
        self.lstm_actor = SimpleNamespace(hidden_size=1)

    def set_training_mode(self, mode):
        self.train(mode)

    def action_masks(self, obs):
        return torch.ones((len(obs), 63), dtype=torch.bool)

    def get_distribution(self, obs, state, starts):
        # The first coordinate accumulates in recurrent state. The prefix
        # changes the near-range 5A margin at the supervised decision.
        history = obs[:, 0].cumsum(0) + state[0].flatten()
        logits = obs.new_full((len(obs), 63), -100.)
        logits[:, 0] = history
        logits[:, 1] = self.shared
        return SimpleNamespace(distribution=Categorical(logits=logits)), (
            history[-1:].reshape_as(state[0]), state[1])


def test_guard_acts_only_on_loss_of_an_agreed_teacher_choice():
    obs = np.array([[1.], [0.], [-2.]], dtype=np.float32)
    target = np.zeros((2, 63), dtype=bool)
    target[:, 0] = True
    actor = SharedActor()
    batch = TeacherChurnBatch(TeacherChurnConfig(1.), obs, 1, np.array([1, 2]), target, {})
    batch.begin(actor)
    assert batch.agreed.tolist() == [True, False]
    assert batch.loss(actor).item() == 0.
    with torch.no_grad():
        actor.shared.fill_(-.2)
    assert batch.loss(actor).item() == 0.
    with torch.no_grad():
        actor.shared.fill_(.2)
    loss = batch.loss(actor)
    assert loss.item() > 0.
    loss.backward()
    assert actor.shared.grad.item() > 0.
    assert batch.audit(actor)["violations"] == 1
    assert actor.training


def test_protection_reduces_cross_context_spillover_and_retains_update():
    results = []
    for coefficient in (0., .5):
        actor = SharedActor()
        target = np.zeros((1, 63), dtype=bool)
        target[0, 0] = True
        batch = TeacherChurnBatch(TeacherChurnConfig(coefficient),
                                  np.array([[.7]], np.float32), 0, np.array([0]), target, {})
        batch.begin(actor)
        optimizer = torch.optim.SGD(actor.parameters(), lr=.1)
        for _ in range(5):
            # Positive advantage for 5B in a separate middle-range context.
            dist, _ = actor.get_distribution(torch.tensor([[0.]]), (
                torch.zeros(1, 1, 1), torch.zeros(1, 1, 1)), torch.zeros(1))
            loss = -dist.distribution.probs[0, 1] + coefficient * batch.loss(actor)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        results.append((actor.shared.item(), batch.audit(actor)["max_log_mass_drop"]))
    assert 0 < results[1][0] < results[0][0]
    assert 0 < results[1][1] < results[0][1]


def test_sampler_stays_in_train_and_keeps_prefix():
    obs = np.arange(12, dtype=np.float32).reshape(12, 1)
    valid = np.zeros(12, dtype=bool)
    valid[[8, 9, 11]] = True
    sets = np.zeros((12, 63), dtype=bool)
    sets[valid, 0] = True

    def episodes(game):
        assert game == "train"
        yield dict(obs=obs, valid=valid, acceptable_actions=sets, seat=1, phase=3)

    data = SimpleNamespace(train=["train"], validation=["validation"], episodes=episodes)
    config = TeacherChurnConfig(1., window=4, max_nodes=2)
    batch = sample_teacher_churn(data, config, 1, 40)
    duplicate = sample_teacher_churn(data, config, 1, 40)
    assert batch.start == 8 and np.array_equal(batch.observations, obs)
    assert batch.source == duplicate.source and len(batch.indices) == 2
    with pytest.raises(ValueError, match="training split"):
        sample_teacher_churn(SimpleNamespace(train=["validation"], validation=["validation"]), config, 1, 40)


def test_response_ppo_consumes_guard_without_changing_rollout_data():
    torch.set_num_threads(1)
    model = ResponsePPO.load(SOURCE, device="cpu", n_steps=4, batch_size=4, n_epochs=1)
    fill(model, 1)
    # Use a separate native recording from the one used by fill().
    path = ROOT / "rl/runs/position-residual-ppo-20261103/formal/before-context/game-000.npz"
    with np.load(path) as saved:
        obs = saved["obs"][:12, :1481]
    with torch.no_grad():
        starts = torch.zeros(len(obs))
        starts[0] = 1
        state = tuple(torch.zeros(1, 1, 256) for _ in range(2))
        logits = model.policy.get_distribution(torch.as_tensor(obs), state, starts)[0].distribution.logits
    indices = np.array([3, 6, 10])
    sets = np.zeros((len(indices), 63), dtype=bool)
    sets[np.arange(len(indices)), logits[indices].argmax(1).numpy()] = True
    model.teacher_churn_batch = TeacherChurnBatch(
        TeacherChurnConfig(.5), obs, 0, indices, sets, {})
    advantages = model.rollout_buffer.advantages.copy()
    before = model.policy.value_net.weight.detach().clone()
    np.random.seed(17)
    model.train()
    assert model.teacher_churn_report["protected"] == 3
    assert np.isfinite(model.teacher_churn_report["mean_minibatch_penalty"])
    assert not torch.equal(model.policy.value_net.weight, before)
    assert np.array_equal(model.rollout_buffer.advantages.reshape(-1), advantages.T.reshape(-1))
