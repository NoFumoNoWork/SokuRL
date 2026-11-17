"""Causal, reward-free action proposals from archived native action counts."""

import torch
from torch import nn
from torch.nn import functional as F

from .danger_contract import ACTION63_CHARACTER_INDEX, ACTION63_CONTROL_INDEX, FIGHTER_WIDTH


class FrequencyGuide(nn.Module):
    """Marisa proposals partitioned by distance and both fighters' airborne state."""

    def __init__(self, artifact, *, rate=.1, minimum_count=5):
        super().__init__()
        if not 0 < rate < 1 or minimum_count < 1:
            raise ValueError("Invalid exploration rate or native count threshold")
        mapping = {int(native): sorted(set(commands))
                   for native, commands in artifact["native_action_to_commands"].items() if commands}
        legal_indices = tuple(sorted(mapping))
        commands = torch.zeros(len(legal_indices), 65)
        counts = torch.zeros(12, len(legal_indices))
        for index, native in enumerate(legal_indices):
            if any(not 0 <= command < 63 for command in mapping[native]):
                raise ValueError("Native ordinary frequency table contains an invalid Action65 index")
            commands[index, mapping[native]] = 1
        for row in artifact["contexts"]:
            bucket = row["distance"] * 4 + row["own_air"] * 2 + row["enemy_air"]
            counts[bucket] = torch.tensor([row["counts"].get(str(native), 0) for native in legal_indices])
        self.rate = rate
        self.register_buffer("commands", commands)
        self.register_buffer("counts", counts.masked_fill(counts < minimum_count, 0))

    def forward(self, observations, mask):
        """Distribute each native count across the corresponding legal commands."""
        distance = (observations[:, 8] - observations[:, 8 + FIGHTER_WIDTH]).abs()
        own_air = observations[:, 9] > 0
        enemy_air = observations[:, 9 + FIGHTER_WIDTH] > 0
        bucket = 4 * ((distance >= 120).long() + (distance >= 280).long())
        bucket = bucket + 2 * own_air.long() + enemy_air.long()
        legal = self.commands[None, :, :] * mask[:, None, :]
        weights = legal / legal.sum(dim=2, keepdim=True).clamp_min(1)
        scores = (weights * self.counts[bucket, :, None]).sum(dim=1)
        marisa_free = (observations[:, ACTION63_CHARACTER_INDEX] == 1) & (mask[:, :63].sum(dim=1) > 1)
        # Only known free decision windows were admitted by the offline pilot.
        marisa_free &= observations[:, ACTION63_CONTROL_INDEX] == 0
        scores = scores * marisa_free[:, None]
        return scores / scores.sum(dim=1, keepdim=True).clamp_min(1)

    @torch.no_grad()
    def bias(self, reference_log_probs, observations, mask):
        """Match a fixed exploration mixture at the reference policy; detach the offset."""
        proposal = self(observations, mask)
        chosen = proposal > 0
        log_bonus = proposal.clamp_min(torch.finfo(proposal.dtype).tiny).log()
        log_bonus = log_bonus + proposal.new_tensor(self.rate / (1 - self.rate)).log()
        return F.softplus(log_bonus - reference_log_probs.masked_fill(~chosen, 0)).masked_fill(~chosen, 0)
