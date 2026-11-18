"""Finite exposure hints for ordinary moves; no reward ranking or BC target."""

import torch

from .danger_contract import ACTION63_CHARACTER_INDEX, ACTION63_CONTROL_INDEX, FIGHTER_WIDTH
from .frequency_oge import FrequencyGuide


class SlotGuide(FrequencyGuide):
    """Freeze this table during a rollout and all its PPO epochs.

    Exposure is an attempted command, never a claim of mastery or effectiveness.
    Counts are updated only after the optimizer has consumed the rollout.
    """

    def __init__(self, artifact, *, strength=3., exposure_budget=20):
        super().__init__(artifact)
        if not 0 < strength <= 5 or exposure_budget < 1:
            raise ValueError('Invalid bounded hint configuration')
        self.strength, self.exposure_budget = strength, exposure_budget
        self.enemy_character = artifact['enemy_character']
        self.register_buffer('exposures', torch.zeros_like(self.counts))
        self.register_buffer('enabled', torch.ones(()))

    def context(self, x):
        distance = (x[:, 8] - x[:, 8 + FIGHTER_WIDTH]).abs()
        bucket = 4 * ((distance >= 120).long() + (distance >= 280).long())
        bucket += 2 * (x[:, 9] > 0).long() + (x[:, 9 + FIGHTER_WIDTH] > 0).long()
        gate = (x[:, ACTION63_CONTROL_INDEX] == 0) & (x[:, ACTION63_CHARACTER_INDEX] == 1)
        gate &= x[:, ACTION63_CHARACTER_INDEX + FIGHTER_WIDTH] == self.enemy_character
        return bucket, gate

    @torch.no_grad()
    def offset(self, x, mask):
        bucket, gate = self.context(x)
        legal = self.commands[None, :, :63] * mask[:, None, :63]
        aliases = legal / legal.sum(2, keepdim=True).clamp_min(1)
        original = self.counts[bucket]
        # Normalize before discounting so a retiring proposal cannot cause
        # the remaining hints to grow and keep the total guidance permanent.
        weight = original / original.amax(1, keepdim=True).clamp_min(1)
        remaining = (1 - self.exposures[bucket] / self.exposure_budget).clamp_min(0)
        scores = (aliases * (weight * remaining)[:, :, None]).sum(1).clamp_max(1)
        return self.enabled * self.strength * scores * gate[:, None]

    @torch.no_grad()
    def observe(self, observations, primary_actions):
        bucket, gate = self.context(observations)
        valid = gate & (primary_actions < 63)
        chosen = primary_actions[valid].long()
        native = self.commands[:, chosen].T
        self.exposures.index_add_(0, bucket[valid], native)

    def apply(self, ordinary, x, mask):
        return (ordinary + self.offset(x, mask)).log_softmax(1)
