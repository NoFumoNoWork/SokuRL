"""Opt-in factual Action63 PPO with a lightweight spatial token pool."""

from copy import deepcopy

import torch
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from torch import nn

from .factual_history_ppo import CurrentFeatures1547, FactualHistoryPolicy, FactualHistoryPPO


class SpatialPool(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.output = nn.Linear(width*7, width)

    @staticmethod
    def inputs(tokens):
        patches = tokens[:, 3:].reshape(len(tokens), 4, 6, tokens.shape[-1])
        patches = patches.reshape(len(tokens), 2, 2, 2, 3, tokens.shape[-1]).mean(dim=(2, 4))
        return torch.cat((tokens[:, :3].flatten(1), patches.flatten(1)), dim=1)

    def forward(self, tokens, *, src_key_padding_mask):
        return self.output(self.inputs(tokens))[:, None]


class NoAttentionFeatures(CurrentFeatures1547):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.layout.special_slots or self.patch_count != 24:
            raise ValueError('Spatial pool requires the factual 4x6 patch layout')
        self.spatial = SpatialPool(self.output[0].in_features)


class NoAttentionPolicy(FactualHistoryPolicy):
    features_type = NoAttentionFeatures

    def replay_episode_state(self, observations, initial):
        """Replay a single uninterrupted BO3 history from its reset state."""
        features = self.extract_features(observations).unsqueeze(1)
        _, actor = self.lstm_actor(features, initial.pi)
        _, critic = self.lstm_critic(features, initial.vf)
        return RNNStates(actor, critic)


class NoAttentionPPO(FactualHistoryPPO):
    policy_type = NoAttentionPolicy


def transfer(source, target, pool):
    """Copy original tensors and Adam moments for common parameters by name."""
    original = source.policy.state_dict()
    destination = target.policy.state_dict()
    copied = set()
    for name in destination:
        if '.spatial.' in name:
            key = name.split('.spatial.', 1)[1]
            destination[name] = pool.state_dict()[key].to(destination[name].device)
        else:
            destination[name] = original[name].to(destination[name].device)
            copied.add(name)
    if copied != {name for name in original if '.spatial.' not in name}:
        raise ValueError('Unexpected migration outside the spatial module')
    target.policy.load_state_dict(destination, strict=True)
    old_params = dict(source.policy.named_parameters())
    new_params = dict(target.policy.named_parameters())
    kept = 0
    for name in copied & new_params.keys():
        old, new = old_params[name], new_params[name]
        if old in source.policy.optimizer.state:
            target.policy.optimizer.state[new] = {
                k: v.detach().clone().to(new.device) if torch.is_tensor(v) else deepcopy(v)
                for k, v in source.policy.optimizer.state[old].items()
            }
            kept += 1
    target.num_timesteps = source.num_timesteps
    target._n_updates = source._n_updates
    return dict(copied_tensors=len(copied), retained_optimizer_states=kept)
