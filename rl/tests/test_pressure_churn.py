from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from soku_rl.policy.action63 import INDEX
from soku_rl.rl.pressure_churn import (
    BASE_WIDTH, OFFSETS, RECEIVING_COMBO, WIDTH, PressureChurnBatch,
    PressureChurnConfig, sustained_damage_nodes,
)
from soku_rl.rl.response_window_ppo import ResponseCallback, ResponsePPO
from test_response_window_ppo import SOURCE, fill


class Policy(nn.Module):
    device = torch.device("cpu")
    lstm_actor = SimpleNamespace(hidden_size=1)

    def __init__(self):
        super().__init__()
        self.attack = nn.Parameter(torch.tensor(0.))

    def set_training_mode(self, mode):
        self.train(mode)

    def get_distribution(self, obs, state, starts):
        logits = obs.new_full((len(obs), 63), -torch.inf)
        logits[:, INDEX["5A"]] = self.attack
        logits[:, INDEX["5move"]] = 0.
        return SimpleNamespace(distribution=Categorical(logits=logits)), state


def test_pressure_candidates_require_observed_continuity():
    obs = np.zeros((4, WIDTH), np.float32)
    obs[:, BASE_WIDTH + 2] = 52
    obs[:, BASE_WIDTH + 12] = [52, 52, 51, 52]
    obs[:, RECEIVING_COMBO] = [1, 1, 1, 0]
    obs[:, WIDTH - len(OFFSETS) + 1] = [1, 0, 1, 1]
    np.testing.assert_array_equal(sustained_damage_nodes(obs), [0])


def test_pressure_weight_depends_only_on_excess_and_is_bounded():
    policy, reference = Policy(), Policy()
    config = PressureChurnConfig(.5)
    batch = PressureChurnBatch(config, np.zeros((2, 1), np.float32), 0, np.array([1]), {}, reference)
    batch.begin(policy)
    assert batch.loss(policy).item() == 0.
    with torch.no_grad():
        policy.attack.fill_(.3)
    first = batch.audit(policy)["mean_effective_weight"]
    assert 0. < first < config.coefficient
    with torch.no_grad():
        policy.attack.fill_(1.)
    assert batch.audit(policy)["mean_effective_weight"] == config.coefficient
    batch.loss(policy).backward()
    assert policy.attack.grad.item() > 0 and reference.attack.grad is None
    with torch.no_grad():
        policy.attack.fill_(.3)
    assert batch.audit(policy)["mean_effective_weight"] == first


def test_diagnostic_stun_screen_keeps_all_actual_choices_and_only_excludes_forced():
    torch.set_num_threads(1)
    model = ResponsePPO.load(SOURCE, device="cpu", n_steps=4, batch_size=4, n_epochs=1)
    fill(model)
    callback = ResponseCallback(SimpleNamespace(_start_decision=lambda _: None,
                                _observe_native=lambda *_: None), narrow_stun=True,
                                apply_response_filter=False)
    callback.model = model
    for step in range(4):
        decision = callback.window.begin(0, 1, step * 4, INDEX["5A"], True)
        callback.rows.append([(decision, True), (None, False)])
    old_advantages = model.rollout_buffer.advantages.copy()
    callback._on_rollout_end()
    assert callback.diagnostic_keep[0, 0] == 0
    np.testing.assert_array_equal(model.rollout_buffer.actor_keep, [[1, 0]] * 4)
    np.testing.assert_array_equal(model.rollout_buffer.advantages, old_advantages)
    assert callback.summaries[0]["actor_samples"] == 4 and not callback.summaries[0]["filter_applied"]
