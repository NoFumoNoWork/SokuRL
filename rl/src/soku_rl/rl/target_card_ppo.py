"""Recurrent PPO for the packed slot-card action contract."""

from copy import deepcopy

from gymnasium import spaces
import numpy as np
from sb3_contrib.common.recurrent.type_aliases import RNNStates
import torch

from .action_state_history_bc import OFFSETS, WIDTH
from .card_hand_residual import (HISTORY_WIDTH, RecurrentTargetCardResidual, SharedTargetCardResidual,
                                 target_card_distribution)
from .danger_contract import ACTION63_CONTROL_INDEX
from .factual65_policy import CardFactualPolicy
from .factual_history_ppo import CurrentFeatures1547
from .factual_no_attention import NoAttentionPPO, NoAttentionPolicy
from .response_window_ppo import ResponseBuffer
from .target_card_view import ORDINARY_ACTIONS, PREPARE_CHOICES, PRIMARY_CHOICES


OBSERVATION_WIDTH = WIDTH + HISTORY_WIDTH
ACTION_COUNT = PRIMARY_CHOICES * PREPARE_CHOICES
SHARED_TARGET_CARD_ARCHITECTURE = 'target_card_shared_ppo5000'


class TargetCardPolicy(NoAttentionPolicy):
    """Pack the two Actor LSTMs in the rollout state; Critic uses its first slice."""

    recurrent_slices = 2

    def make_card_head(self):
        return RecurrentTargetCardResidual(self)

    def __init__(self, observation_space, action_space, lr_schedule, oge_artifact=None, **kwargs):
        if observation_space.shape != (OBSERVATION_WIDTH,) or action_space.n != ACTION_COUNT:
            raise ValueError("Require visible factual history and packed target-card actions")
        super().__init__(spaces.Box(-np.inf, np.inf, (WIDTH,), np.float32),
                         spaces.Discrete(ORDINARY_ACTIONS), lr_schedule, **kwargs)
        self.card = self.make_card_head()
        self.observation_space = observation_space
        self.action_space = action_space
        self.lstm_hidden_state_shape = (self.recurrent_slices, 1, self.lstm_actor.hidden_size)
        self.optimizer.add_param_group({"params": list(self.card.parameters()), "group_name": "slot_card_actor"})
        self.configure_oge(oge_artifact)

    def configure_oge(self, artifact):
        from .slot_oge import SlotGuide
        self.oge = None if artifact is None else SlotGuide(artifact).to(self.device)

    def _split(self, observations):
        x = observations[:, :WIDTH].clone()
        used = observations[:, WIDTH:]
        padded = (observations == 0).all(dim=1)
        x[padded, -len(OFFSETS)] = 1
        mask = CardFactualPolicy.action_masks(x)
        code = (x[:, ACTION63_CONTROL_INDEX] * 65).round()
        x[:, ACTION63_CONTROL_INDEX] = code.masked_fill(code > 63, 0) / 63
        return x, used, mask

    def _actor(self, x, used, mask, features, state, starts):
        latent, ordinary_next = self._process_sequence(features, tuple(t[:1] for t in state), starts, self.lstm_actor)
        actor = self.mlp_extractor.forward_actor(latent) + self.history_encoder(x[:, 1481:])
        ordinary = super()._distribution(x, actor).distribution.logits
        ordinary = ordinary.masked_fill(~mask[:, :63], -torch.inf).log_softmax(dim=1)
        if self.oge is not None:
            ordinary = self.oge.apply(ordinary, x, mask)
        slots, next_state = self._card_scores(x, used, actor, ordinary_next, state, starts)
        return target_card_distribution(ordinary, slots, mask[:, 64:]), next_state

    def _card_scores(self, x, used, actor, ordinary_next, state, starts):
        facts = self.card.hand_features(x, used)
        card_features = self.card.features(x) + self.card.hand_to_lstm(facts)
        card_hidden, card_next = self._process_sequence(card_features, tuple(t[1:] for t in state), starts, self.card.lstm)
        card_actor = self.card.actor(torch.cat((card_hidden, card_features), dim=1))
        slots = self.card.slot_logits(x, torch.cat((card_actor, facts), dim=1))
        next_state = tuple(torch.cat((a, b), dim=0) for a, b in zip(ordinary_next, card_next, strict=True))
        return slots, next_state

    def _critic(self, features, state, starts):
        values, following = self._process_sequence(features, tuple(t[:1] for t in state), starts, self.lstm_critic)
        if self.recurrent_slices == 2:
            following = tuple(torch.cat((t, torch.zeros_like(t)), dim=0) for t in following)
        return self.value_net(self.mlp_extractor.forward_critic(values)), following

    def get_distribution(self, obs, lstm_states, episode_starts):
        x, used, mask = self._split(obs)
        return self._actor(x, used, mask, self.extract_features(x), lstm_states, episode_starts)

    def predict_values(self, obs, lstm_states, episode_starts):
        x, _, _ = self._split(obs)
        values, _ = self._critic(self.extract_features(x), lstm_states, episode_starts)
        return values

    def forward(self, obs, lstm_states, episode_starts, deterministic=False):
        x, used, mask = self._split(obs)
        features = self.extract_features(x)
        dist, pi = self._actor(x, used, mask, features, lstm_states.pi, episode_starts)
        values, vf = self._critic(features, lstm_states.vf, episode_starts)
        actions = dist.get_actions(deterministic=deterministic)
        return actions, values, dist.log_prob(actions), RNNStates(pi, vf)

    def evaluate_actions(self, obs, actions, lstm_states, episode_starts):
        values, dist = self.evaluate_actor_critic(obs, lstm_states, episode_starts)
        return values, dist.log_prob(actions), dist.entropy()

    def evaluate_actor_critic(self, obs, lstm_states, episode_starts):
        x, used, mask = self._split(obs)
        features = self.extract_features(x)
        dist, _ = self._actor(x, used, mask, features, lstm_states.pi, episode_starts)
        values, _ = self._critic(features, lstm_states.vf, episode_starts)
        return values, dist

    def replay_episode_state(self, observations, initial):
        x, used, _ = self._split(observations)
        features = self.extract_features(x).unsqueeze(1)
        _, pi = self.lstm_actor(features, tuple(t[:1] for t in initial.pi))
        _, vf = self.lstm_critic(features, tuple(t[:1] for t in initial.vf))
        facts = self.card.hand_features(x, used)
        card_features = self.card.features(x) + self.card.hand_to_lstm(facts)
        _, card = self.card.lstm(card_features.unsqueeze(1), tuple(t[1:] for t in initial.pi))
        return RNNStates(tuple(torch.cat(p) for p in zip(pi, card, strict=True)),
                         tuple(torch.cat((t, torch.zeros_like(t))) for t in vf))


class TargetCardPPO(NoAttentionPPO):
    policy_type = TargetCardPolicy

    def _setup_model(self):
        super()._setup_model()
        self.reset_live_buffer()

    def reset_live_buffer(self):
        layers, _, width = self.policy.lstm_hidden_state_shape
        shape = (layers, self.n_envs, width)
        self.rollout_buffer = ResponseBuffer(self.n_steps, self.observation_space, self.action_space,
                                             (self.n_steps, *shape), self.device, gamma=self.gamma,
                                             gae_lambda=self.gae_lambda, n_envs=self.n_envs)
        if self.critic_gae_lambda is not None:
            self.rollout_buffer.critic_gae_lambda = self.critic_gae_lambda
        self._last_lstm_states = RNNStates(*(tuple(torch.zeros(shape, device=self.device) for _ in range(2))
                                              for _ in range(2)))


class SharedTargetCardPolicy(TargetCardPolicy):
    """Train packed card choices using the original PPO5000 Actor and Critic."""

    features_type = CurrentFeatures1547
    recurrent_slices = 1

    def make_card_head(self):
        return SharedTargetCardResidual()

    def _card_scores(self, x, used, actor, ordinary_next, state, starts):
        return self.card(x, actor, used), ordinary_next

    def replay_episode_state(self, observations, initial):
        # Keep native history intact; bound the attention encoder's temporary size.
        pi, vf = initial.pi, initial.vf
        for chunk in observations.split(512):
            x, _, _ = self._split(chunk)
            features = self.extract_features(x).unsqueeze(1)
            _, pi = self.lstm_actor(features, pi)
            _, vf = self.lstm_critic(features, vf)
        return RNNStates(pi, vf)


class SharedTargetCardPPO(TargetCardPPO):
    policy_type = SharedTargetCardPolicy


def initialize_target_ppo(base, head, env, seed, *, shared=False):
    keys = ("learning_rate", "n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda", "clip_range",
            "clip_range_vf", "normalize_advantage", "ent_coef", "vf_coef", "max_grad_norm", "target_kl",
            "critic_gae_lambda")
    cls = SharedTargetCardPPO if shared else TargetCardPPO
    model = cls(cls.policy_type, env, device="cpu", seed=seed, policy_kwargs=dict(base.policy_kwargs),
                **{name: getattr(base, name) for name in keys})
    weights = dict(base.policy.state_dict())
    weights.update({f"card.{name}": value for name, value in head.items()})
    model.policy.load_state_dict(weights, strict=True)
    old = dict(base.policy.named_parameters())
    for name, parameter in model.policy.named_parameters():
        if name in old and old[name] in base.policy.optimizer.state:
            model.policy.optimizer.state[parameter] = deepcopy(base.policy.optimizer.state[old[name]])
    return model
