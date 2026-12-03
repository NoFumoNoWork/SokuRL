"""Frozen shared-policy replay must preserve the canonical per-BO3 LSTM states."""
from types import SimpleNamespace

import torch
from torch import nn

from soku_rl.rl.combat_branch_bc import ActualRecurrentHistory, FrozenSharedRecurrentHistory
from soku_rl.rl.target_card_ppo import SharedTargetCardPolicy


class SmallPolicy(nn.Module):
    lstm_hidden_state_shape = (1, 1, 8)

    def __init__(self):
        super().__init__()
        self.extract_features = nn.Linear(3, 6)
        self.lstm_actor = nn.LSTM(6, 8)
        self.lstm_critic = nn.LSTM(6, 8)
        self.batch_sizes = []

    def _split(self, obs):
        self.batch_sizes.append(len(obs))
        return obs, None, None

    def set_training_mode(self, mode):
        self.train(mode)


def test_frozen_cache_preserves_exact_state_through_bo3_reset_and_retirement():
    raw = SimpleNamespace(slots=[4, 1])
    replay = SharedTargetCardPolicy.replay_episode_state
    full = ActualRecurrentHistory(replay_episode_state=replay)
    cached = FrozenSharedRecurrentHistory(raw, replay_episode_state=replay)
    # One thread keeps the small test independent of the host's BLAS thread count.
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(915)
            policy = SmallPolicy()
            full_model, cached_model = (SimpleNamespace(policy=policy, device='cpu') for _ in range(2))
            observations = torch.randn(1600, 2, 3)
            for i, row in enumerate(observations):
                # A terminal resets just the corresponding physical slot's prefix.
                # At 1538 a callback stops the rollout before SB3 installs its live
                # state. Slot 1 still needs the observation already seen at this step.
                done = [i in (1033, 1538), i == 1570]
                if len(raw.slots) == 1:
                    row = row[1:]
                    done = done[1:]
                for history in (full, cached):
                    history.locals = dict(obs_tensor=row, dones=done)
                    history._on_step()
                if i == 1538:
                    raw.slots = [1]
                    for history in (full, cached):
                        history.histories = history.histories[1:]
                if i not in (255, 510, 511, 512, 1023, 1032, 1033, 1035, 1537, 1538, 1545, 1570, 1599):
                    continue
                rng = torch.get_rng_state()
                full.refresh(full_model)
                policy.batch_sizes.clear()
                cached.refresh(cached_model)
                assert torch.equal(rng, torch.get_rng_state())
                actual = cached_model._last_lstm_states
                expected = full_model._last_lstm_states
                assert all(torch.equal(x, y) for x, y in zip(
                    (*expected.pi, *expected.vf), (*actual.pi, *actual.vf), strict=True))
                assert all(len(h) < 512 for h in cached.histories)
                if i == 512:
                    assert policy.batch_sizes == [1, 1]
                if i == 1032:
                    assert policy.batch_sizes == [9, 9]
                if i == 1033:
                    assert set(cached.prefix_states) == {1}
                    assert all(torch.count_nonzero(x[:, 0]) == 0 for x in (*actual.pi, *actual.vf))
                if i == 1545:
                    assert set(cached.prefix_states) == {1}
                if i == 1570:
                    assert cached.prefix_states == {}
                    assert all(torch.count_nonzero(x) == 0 for x in (*actual.pi, *actual.vf))
    finally:
        torch.set_num_threads(threads)
