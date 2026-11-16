"""Native 1547-frame-history adapter for the existing Action63 recurrent PPO."""
from collections import deque

import numpy as np
import torch
from sb3_contrib import RecurrentPPO

from .action_state_history_bc import (
    FIELDS, OFFSETS, WIDTH, FactualHistoryEncoder, encode_records, load_actor,
    observed_records,
)
from .position_residual_ppo import (
    CurrentFeatures1506, PositionHistoryView, PositionResidualPolicy, policy_kwargs,
)
from .response_window_ppo import ResponseBuffer, ResponsePPO


class CurrentFeatures1547(CurrentFeatures1506):
    input_width = WIDTH


class FactualHistoryPolicy(PositionResidualPolicy):
    input_width = WIDTH
    features_type = CurrentFeatures1547
    history_encoder_type = FactualHistoryEncoder

    def evaluate_actions(self, obs, actions, lstm_states, episode_starts):
        # SB3 pads recurrent batches with all-zero rows. Only evaluate_actions
        # receives those rows, and the original PPO mask excludes their loss.
        padded = (obs == 0).all(dim=1)
        if padded.any():
            obs = obs.clone()
            obs[padded, -len(OFFSETS)] = 1
        return super().evaluate_actions(obs, actions, lstm_states, episode_starts)


class FactualHistoryPPO(RecurrentPPO):
    policy_type = FactualHistoryPolicy

    def __init__(self, *args, critic_gae_lambda=None, **kwargs):
        self.critic_gae_lambda = critic_gae_lambda
        super().__init__(*args, **kwargs)

    def _setup_model(self):
        super()._setup_model()
        if type(self.policy) is not self.policy_type or self.gamma != 1:
            raise ValueError("Exact factual-history policy and native-duration gamma required")
        self.rollout_buffer = ResponseBuffer(
            self.n_steps, self.observation_space, self.action_space,
            (self.n_steps, 1, self.n_envs, 256), self.device,
            gamma=self.gamma, gae_lambda=self.gae_lambda, n_envs=self.n_envs,
        )
        if self.critic_gae_lambda is not None:
            if not 0 < self.critic_gae_lambda <= 1:
                raise ValueError("Critic GAE lambda must be in (0, 1]")
            self.rollout_buffer.critic_gae_lambda = self.critic_gae_lambda

    train = ResponsePPO.train


def initialize_factual_ppo(checkpoint, env, settings, seed):
    actor, _ = load_actor(checkpoint, "cpu")
    kwargs = policy_kwargs()
    kwargs["features_extractor_class"] = CurrentFeatures1547
    model = FactualHistoryPPO(FactualHistoryPolicy, env, device="cpu", seed=seed,
                             policy_kwargs=kwargs, **settings)
    weights = dict(actor.base.state_dict())
    weights.update({f"history_encoder.{k}": v for k, v in actor.history_encoder.state_dict().items()})
    model.policy.load_state_dict(weights, strict=True)
    if model.policy.optimizer.state or model.num_timesteps or model._n_updates:
        raise RuntimeError("BC transfer requires fresh PPO optimizer and counters")
    return model, actor


class FactualHistoryRing:
    def __init__(self):
        self.rows = deque(maxlen=max(OFFSETS) + 1)
        self.frame = None

    def clear(self):
        self.rows.clear()
        self.frame = None

    def add(self, frame, record):
        record = np.asarray(record, np.float32)
        if frame == self.frame:
            if not np.array_equal(self.rows[-1], record):
                raise ValueError("Native factual record differs at the same frame")
            return
        if frame < 0 or (self.frame is not None and frame != self.frame + 1):
            raise ValueError("Missing native factual frame")
        self.rows.append(record.copy())
        self.frame = frame

    def vector(self):
        return encode_records(np.stack(self.rows), np.array([len(self.rows) - 1]))[0]


class FactualHistoryView(PositionHistoryView):
    input_width = WIDTH
    ring_type = FactualHistoryRing

    @staticmethod
    def native_record(native):
        return [player[field] for player in native.players for field in FIELDS]

    @staticmethod
    def observation_record(row):
        return observed_records(row[None, :])[0]

    def check_terminal(self, row, extra):
        if not np.array_equal(self.observation_record(row), extra[:10]):
            raise ValueError("Terminal native factual record differs from observation")
