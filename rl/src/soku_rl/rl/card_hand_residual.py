"""Action65 card decisions over an intact, frozen factual Action63 actor."""

import math
from copy import deepcopy

import numpy as np
import torch
from stable_baselines3.common.distributions import CategoricalDistribution
from torch import nn

from .danger_contract import ACTION63_CONTROL_INDEX, CATEGORIES, NUMERIC
from .factual65_policy import CardFactualPolicy
from .factual_history_ppo import FactualHistoryPolicy
from .factual_no_attention import NoAttentionPolicy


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

    def hand_features(self, observations, used):
        hand = observations[:, HAND_START:HAND_START + 2 * HAND_SLOTS]
        return self.hand_facts(hand, used)

    def hand_facts(self, hand, used):
        if used.shape != (len(hand), HISTORY_WIDTH):
            raise ValueError('One confirmed-card history row per observation required')
        card_ids = hand[:, ::2].long()
        costs = hand[:, 1::2]
        hand_count = (card_ids >= 0).sum(dim=1, keepdim=True)
        selected_cost = costs[:, :1]
        affordable = (selected_cost > 0) & (selected_cost <= hand_count) & (card_ids[:, :1] >= 0)
        return torch.cat((self.card_embedding(card_ids + 1).flatten(1), costs / HAND_SLOTS,
                          hand_count / HAND_SLOTS, affordable.to(hand.dtype),
                          self.card_embedding(used[:, 0].long() + 1),
                          used[:, 1:2].clamp_min(0).log1p() / 10,
                          self.used_counts(used[:, 2:].log1p())), dim=1)

    def forward(self, observations, actor, used):
        return self.output(torch.cat((actor, self.hand_features(observations, used)), dim=1))


class RecurrentCardResidual(CardHandResidual):
    """Independent spatial and recurrent actor for E/F; one causal seat at a time."""

    def __init__(self, base):
        super().__init__()
        self.features = deepcopy(base.features_extractor)
        self.lstm = deepcopy(base.lstm_actor)
        self.actor = nn.Sequential(nn.Linear(self.lstm.hidden_size + self.lstm.input_size, 128),
                                   nn.LayerNorm(128), nn.GELU())
        self.hand_to_lstm = nn.Linear(self.output[0].in_features - 128, self.lstm.input_size, bias=False)
        nn.init.zeros_(self.hand_to_lstm.weight)
        self.requires_grad_(True)

    def recurrent_facts(self, observations, used, state):
        facts = self.hand_features(observations, used)
        features = self.features(observations) + self.hand_to_lstm(facts)
        recurrent, state = self.lstm(features.unsqueeze(1), state)
        actor = self.actor(torch.cat((recurrent.squeeze(1), features), dim=1))
        return torch.cat((actor, facts), dim=1), state

    def forward(self, observations, used, state=None):
        facts, state = self.recurrent_facts(observations, used, state)
        return self.output(facts), state


class TargetCardSlots:
    def initialize_slots(self):
        self.slot = nn.Linear(self.output[0].in_features, 2 * HAND_SLOTS)
        nn.init.zeros_(self.slot.weight)
        nn.init.zeros_(self.slot.bias)
        # Warm-start the cast prior on the selected card, like the old F action.
        with torch.no_grad():
            self.slot.bias[HAND_SLOTS] = 4.

    def load_card_bc(self, weights):
        missing, unexpected = self.load_state_dict(weights, strict=False)
        if set(missing) != {"slot.weight", "slot.bias"} or unexpected:
            raise ValueError("Expected a compatible original aBC checkpoint")

    def slot_logits(self, observations, facts):
        return self.hand_slot_logits(observations[:, HAND_START:HAND_START + 2 * HAND_SLOTS], facts)

    def hand_slot_logits(self, hand, facts):
        eligible = hand[:, ::2] >= 0
        slots = self.slot(facts).view(-1, 2, HAND_SLOTS)
        slots = slots.masked_fill(~eligible[:, None, :], torch.finfo(slots.dtype).min)
        logits = self.output(facts)[:, :, None] + slots.log_softmax(dim=2)
        return logits.masked_fill(~eligible[:, None, :], -torch.inf)


class RecurrentTargetCardResidual(RecurrentCardResidual, TargetCardSlots):
    """Predict prepare and cast slots separately over the same visible hand."""

    def __init__(self, base):
        super().__init__(base)
        self.initialize_slots()

    def forward(self, observations, used, state=None):
        facts, state = self.recurrent_facts(observations, used, state)
        return self.slot_logits(observations, facts), state


class SharedTargetCardResidual(CardHandResidual, TargetCardSlots):
    """Read the ordinary Actor output and card facts without a second LSTM."""

    def __init__(self):
        super().__init__()
        self.initialize_slots()

    def forward(self, observations, actor, used):
        return self.from_hand(observations[:, HAND_START:HAND_START + 2 * HAND_SLOTS], actor, used)

    def from_hand(self, hand, actor, used):
        facts = torch.cat((actor, self.hand_facts(hand, used)), dim=1)
        return self.hand_slot_logits(hand, facts)


def shared_actor_features(base, observations, state, starts):
    features = base.extract_features(observations)
    latent, next_state = base._process_sequence(features, state, starts, base.lstm_actor)
    return base.mlp_extractor.forward_actor(latent) + base.history_encoder(observations[:, 1481:]), next_state


class FrozenAction63WithCards:
    """Compose an existing PPO policy with a separately trainable card head."""

    def __init__(self, base, residual):
        if type(base) not in (FactualHistoryPolicy, NoAttentionPolicy):
            raise ValueError('Factual or attention-free Action63 base policy required')
        self.base = base
        self.base.set_training_mode(False)
        self.base.requires_grad_(False)
        self.residual = residual

    def ordinary_distribution(self, observations, state, starts):
        # The Action65 executor normalizes active command codes by 65. During
        # E/F execution, Action63 has no equivalent active code. Supply idle to
        # the base and apply the existing forced continuation mask below.
        active = (observations[:, ACTION63_CONTROL_INDEX] * 65).round()
        base_obs = observations.clone()
        base_obs[:, ACTION63_CONTROL_INDEX] = active.masked_fill(active > 63, 0) / 63
        mask = CardFactualPolicy.action_masks(observations)
        with torch.no_grad():
            actor, next_state = shared_actor_features(self.base, base_obs, state, starts)
            ordinary = self.base._distribution(base_obs, actor).distribution.logits
            ordinary = ordinary.masked_fill(~mask[:, :63], -torch.inf).log_softmax(dim=1)
        return base_obs, ordinary, actor, mask[:, 63:], next_state

    def get_distribution(self, observations, state, starts, used):
        _, ordinary, actor, mask, next_state = self.ordinary_distribution(observations, state, starts)
        cards = self.residual(observations, actor, used).masked_fill(~mask, -torch.inf)
        return CategoricalDistribution(65).proba_distribution(torch.cat((ordinary, cards), dim=1)), next_state


class FrozenAction63WithRecurrentCards(FrozenAction63WithCards):
    def get_distribution(self, observations, state, starts, used):
        base_state, card_state = state
        base_obs, ordinary, _, mask, next_base = self.ordinary_distribution(observations, base_state, starts)
        if len(observations) != 1 or starts.numel() != 1:
            raise ValueError('Use separate policy state for each live seat')
        cards, next_card = self.residual(base_obs, used, None if starts.item() else card_state)
        joint = torch.cat((ordinary, cards.masked_fill(~mask, -torch.inf)), dim=1)
        return CategoricalDistribution(65).proba_distribution(joint), (next_base, next_card)


class FrozenAction63WithTargetCards(FrozenAction63WithCards):
    """Frozen inference for the packed TargetCardView action contract."""

    def get_distribution(self, observations, state, starts, used):
        base_state, card_state = state
        base_obs, ordinary, _, mask, next_base = self.ordinary_distribution(observations, base_state, starts)
        if len(observations) != 1 or starts.numel() != 1:
            raise ValueError("Use separate policy state for each live seat")
        cards, next_card = self.residual(base_obs, used, None if starts.item() else card_state)
        return target_card_distribution(ordinary, cards, mask[:, 1:]), (next_base, next_card)


class FrozenAction63WithSharedTargetCards(FrozenAction63WithCards):
    """Use the same Actor state for both ordinary and target-card decisions."""

    def get_distribution(self, observations, state, starts, used):
        base_obs, ordinary, actor, mask, next_state = self.ordinary_distribution(observations, state, starts)
        cards = self.residual(base_obs, actor, used)
        return target_card_distribution(ordinary, cards, mask[:, 1:]), next_state


def target_card_distribution(ordinary, cards, use_mask):
    prepare = nn.functional.pad(cards[:, 0], (1, 0))
    casts = cards[:, 1].masked_fill(~use_mask, -torch.inf)
    primary = torch.cat((ordinary, casts), dim=1)
    packed = (primary[:, :, None] + prepare[:, None, :]).flatten(1)
    return CategoricalDistribution(packed.shape[1]).proba_distribution(packed)
