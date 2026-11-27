"""Frozen action selection for a naturally reached low-HP corner."""

from collections import Counter

import torch

from .danger_contract import FIGHTER_WIDTH, NUMERIC
from .target_card_ppo import OBSERVATION_WIDTH


OWN_X = 8 + NUMERIC.index("x")
ENEMY_X = OWN_X + FIGHTER_WIDTH
ENEMY_HP = 8 + FIGHTER_WIDTH + NUMERIC.index("hp")


class CornerFinisher:
    """Keep the specialist's recurrent state by physical lane until the round ends."""

    def __init__(self, specialist, seed):
        self.specialist = specialist.eval()
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.states = {}
        self.counts = Counter()

    @torch.no_grad()
    def apply(self, slots, observations, starts, actions, log_probabilities):
        if observations.shape != (len(slots), OBSERVATION_WIDTH) or len(set(slots)) != len(slots):
            raise ValueError("Expected one target-card observation per distinct active lane")
        if observations.device.type != "cpu":
            raise ValueError("Frozen native evaluation uses CPU policies")
        for i, slot in enumerate(slots):
            hp = observations[i, ENEMY_HP].item()
            if starts[i] or not 0 < hp <= 500:
                self.states.pop(slot, None)
            if slot not in self.states:
                own_x = observations[i, OWN_X].item()
                target_x = observations[i, ENEMY_X].item()
                if not (0 < hp <= 500 and min(target_x, 1280 - target_x) <= 100
                        and abs(own_x - target_x) <= 160):
                    continue
                shape = self.specialist.lstm_hidden_state_shape
                self.states[slot] = tuple(observations.new_zeros(shape) for _ in range(2))
                self.counts["entries"] += 1
            distribution, self.states[slot] = self.specialist.get_distribution(
                observations[i:i+1], self.states[slot], starts[i:i+1])
            chosen = torch.multinomial(distribution.distribution.probs, 1,
                                       generator=self.generator).flatten()
            actions[i] = chosen[0]
            log_probabilities[i] = distribution.log_prob(chosen)[0]
            self.counts["expert_decisions"] += 1
