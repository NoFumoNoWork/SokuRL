from contextlib import closing

import numpy as np
import pytest
import torch
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from stable_baselines3.common.vec_env import DummyVecEnv

from soku_rl.policy.action63 import INDEX
from soku_rl.rl.action_state_history_bc import OFFSETS, encode_records
from soku_rl.rl.factual_history_ppo import FactualHistoryPPO, FactualHistoryRing, initialize_factual_ppo
from train_factual_churn_audit import CHECKPOINT, FactualContractEnv


def test_live_history_uses_exact_frames_and_clears_episode():
    ring = FactualHistoryRing()
    records = np.zeros((80, 10), dtype=np.float32)
    records[:, 0] = np.arange(len(records))
    for frame, row in enumerate(records):
        ring.add(frame, row)
        expected = encode_records(records[:frame + 1], np.array([frame]))[0]
        np.testing.assert_array_equal(ring.vector(), expected)
    with pytest.raises(ValueError, match="Missing"):
        ring.add(81, records[-1])
    ring.clear()
    ring.add(0, records[0])
    np.testing.assert_array_equal(ring.vector()[-len(OFFSETS):], [1, 0, 0, 0, 0, 0])


def test_factual_ppo_handles_padding_only_in_action_evaluation():
    torch.set_num_threads(1)
    env = DummyVecEnv([FactualContractEnv])
    model, _ = initialize_factual_ppo(CHECKPOINT, env, dict(gamma=1., n_steps=4, batch_size=4), 17)
    obs = torch.zeros(3, 1547)
    obs[:2, -len(OFFSETS)] = 1
    starts = torch.tensor([1., 0., 0.])
    zero = tuple(torch.zeros(1, 1, 256) for _ in range(2))
    states = RNNStates(zero, zero)
    acts = torch.full((3,), INDEX["5move"])
    with pytest.raises(ValueError, match="present0F"):
        model.policy.get_distribution(obs, zero, starts)
    values, log_prob, entropy = model.policy.evaluate_actions(obs, acts, states, starts)
    assert all(torch.isfinite(value).all() for value in (values, log_prob, entropy))
    assert obs[-1].count_nonzero() == 0
    env.close()


def test_full_critic_target_preserves_actor_gae_and_checkpoint(tmp_path):
    torch.set_num_threads(1)
    with closing(DummyVecEnv([FactualContractEnv])) as env:
        model, _ = initialize_factual_ppo(CHECKPOINT, env, dict(
            gamma=1., gae_lambda=.99, critic_gae_lambda=1., n_steps=4, batch_size=4), 17)
        buf = model.rollout_buffer
        buf.rewards[:, 0] = [0, 1, 2, 3]
        buf.values[:, 0] = 0
        buf.episode_starts[:, 0] = [1, 0, 1, 0]
        buf.durations[:, 0] = [4, 2, 3, 4]
        for done, bootstrap in ((True, 0), (False, 10)):
            buf.compute_returns_and_advantage(torch.tensor([10.]), np.array([done]))
            np.testing.assert_allclose(buf.returns[:, 0], [1, 1, 5 + bootstrap, 3 + bootstrap])
            np.testing.assert_allclose(buf.advantages[:, 0], [
                .99**4, 1, 2 + .99**3 * (3 + bootstrap), 3 + bootstrap])
        path = tmp_path / "full-return.zip"
        model.save(path)
        loaded = FactualHistoryPPO.load(path, device="cpu")
        assert loaded.rollout_buffer.critic_gae_lambda == 1.
        assert loaded.rollout_buffer.gae_lambda == .99
