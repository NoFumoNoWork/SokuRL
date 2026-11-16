"""Action65 card decisions over an intact, frozen factual Action63 actor."""

import math

import numpy as np
import torch
from stable_baselines3.common.distributions import CategoricalDistribution
from torch import nn

from .danger_contract import ACTION63_CONTROL_INDEX, CATEGORIES, NUMERIC
from .factual65_policy import CardFactualPolicy
from .factual_history_ppo import FactualHistoryPolicy


HAND_START = 8 + len(NUMERIC) + len(CATEGORIES) + 64
HAND_SLOTS = 5
CARD_IDS = 220
HISTORY_WIDTH = 2 + CARD_IDS  # last ID, elapsed frames, count by ID


def confirmed_card_history(records, *, seat, frames):
    """Encode only that seat's activations confirmed by each observation frame.

    Call with one match's verified records, in chronological order. The same
    function consumes archive native_card_targets and live accounting records.
    A confirmation on frame t is visible in observation t, before its next input.
    """
    frames = np.asarray(frames)
    if (seat not in (0, 1) or frames.ndim != 1 or (frames < 0).any()
            or (np.diff(frames) < 0).any()):
        raise ValueError('One seat and ordered nonnegative observation frames required')
    uses = [(record['frame'], record['card_id']) for record in records if record['seat'] == seat]
    result = np.zeros((len(frames), HISTORY_WIDTH), dtype=np.float32)
    counts = np.zeros(CARD_IDS, dtype=np.int32)
    cursor, last_id, last_frame = 0, -1, -1
    for index, frame in enumerate(frames):
        while cursor < len(uses) and uses[cursor][0] <= frame:
            used_at, card_id = uses[cursor]
            if not 0 <= card_id < CARD_IDS or used_at < max(0, last_frame):
                raise ValueError('Invalid confirmed card activation')
            counts[card_id] += 1
            last_id, last_frame = card_id, used_at
            cursor += 1
        result[index, :2] = last_id, frame - last_frame if last_id >= 0 else -1
        result[index, 2:] = counts
    return result


class CardHandResidual(nn.Module):
    """Encode cards categorically and emit only Change/Use log odds."""

    def __init__(self):
        super().__init__()
        self.card_embedding = nn.Embedding(CARD_IDS + 1, 16, padding_idx=0)
        self.used_counts = nn.Linear(CARD_IDS, 16, bias=False)
        self.output = nn.Sequential(nn.Linear(128 + 16 * 7 + HAND_SLOTS + 3, 64),
                                    nn.GELU(), nn.Linear(64, 2))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.constant_(self.output[-1].bias, math.log(.01 / .98))

    def forward(self, observations, actor, used):
        if used.shape != (len(observations), HISTORY_WIDTH):
            raise ValueError('One confirmed-card history row per observation required')
        hand = observations[:, HAND_START:HAND_START + 2 * HAND_SLOTS]
        card_ids = hand[:, ::2].long()
        costs = hand[:, 1::2]
        hand_count = (card_ids >= 0).sum(dim=1, keepdim=True)
        selected_cost = costs[:, :1]
        affordable = (selected_cost > 0) & (selected_cost <= hand_count) & (card_ids[:, :1] >= 0)
        facts = torch.cat((self.card_embedding(card_ids + 1).flatten(1), costs / HAND_SLOTS,
                           hand_count / HAND_SLOTS, affordable.to(actor.dtype),
                           self.card_embedding(used[:, 0].long() + 1),
                           used[:, 1:2].clamp_min(0).log1p() / 10,
                           self.used_counts(used[:, 2:].log1p())), dim=1)
        return self.output(torch.cat((actor, facts), dim=1))


class FrozenAction63WithCards:
    """Compose an existing PPO policy with a separately trainable card head."""

    def __init__(self, base, residual):
        if type(base) is not FactualHistoryPolicy:
            raise ValueError('Exact factual Action63 base policy required')
        self.base = base
        self.base.set_training_mode(False)
        self.base.requires_grad_(False)
        self.residual = residual

    def get_distribution(self, observations, state, starts, used):
        # The Action65 executor normalizes active command codes by 65. During
        # E/F execution, Action63 has no equivalent active code. Supply idle to
        # the base and apply the existing forced continuation mask below.
        active = (observations[:, ACTION63_CONTROL_INDEX] * 65).round()
        base_obs = observations.clone()
        base_obs[:, ACTION63_CONTROL_INDEX] = active.masked_fill(active > 63, 0) / 63
        mask = CardFactualPolicy.action_masks(observations)
        with torch.no_grad():
            features = self.base.extract_features(base_obs)
            latent, next_state = self.base._process_sequence(features, state, starts, self.base.lstm_actor)
            actor = self.base.mlp_extractor.forward_actor(latent) + self.base.history_encoder(base_obs[:, 1481:])
            ordinary = self.base._distribution(base_obs, actor).distribution.logits
            ordinary = ordinary.masked_fill(~mask[:, :63], -torch.inf).log_softmax(dim=1)
        cards = self.residual(observations, actor, used).masked_fill(~mask[:, 63:], -torch.inf)
        distribution = CategoricalDistribution(65).proba_distribution(torch.cat((ordinary, cards), dim=1))
        return distribution, next_state
