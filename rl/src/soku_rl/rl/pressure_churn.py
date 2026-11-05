"""Bound unwanted attack drift on sustained damage histories without labels."""
from dataclasses import dataclass

import numpy as np
import torch

from soku_rl.policy.action63 import HAS_ATTACK
from .action_state_history_bc import BASE_WIDTH, WIDTH, OFFSETS
from .combat_context import STATE_NAMES
from .danger_tokens import DangerLayout
from .teacher_churn import TeacherChurnBatch


CONTEXT_WIDTH = DangerLayout(0, combat_state=True, current_only=True).context_width
RECEIVING_COMBO = CONTEXT_WIDTH - len(STATE_NAMES) + STATE_NAMES.index("own_receiving_combo_hint")


@dataclass(frozen=True)
class PressureChurnConfig:
    coefficient: float = 0.
    margin: float = .03
    full_weight_excess: float = .10
    window: int = 128
    max_nodes: int = 16

    def __post_init__(self):
        if (not np.isfinite(self.coefficient) or self.coefficient < 0
                or not 0 <= self.margin < 1 or not 0 < self.full_weight_excess <= 1
                or self.window <= 0 or self.max_nodes <= 0):
            raise ValueError("Invalid pressure Churn configuration")


def sustained_damage_nodes(obs):
    if obs.ndim != 2 or obs.shape[1] != WIDTH:
        raise ValueError("Explicit 1547 factual history required")
    current_action = obs[:, BASE_WIDTH + 2]
    past6_action = obs[:, BASE_WIDTH + 12]
    past6_present = obs[:, WIDTH - len(OFFSETS) + 1] == 1
    return np.flatnonzero((obs[:, RECEIVING_COMBO] == 1) & past6_present
                          & (current_action == past6_action))


def sample_pressure_churn(data, config, rng, reference):
    """Sample one window from existing causal training histories, including unlabelled frames."""
    games = sorted(data.train)
    if not games or set(games).intersection(data.validation):
        raise ValueError("Disjoint pressure-reference training split required")
    for game in rng.choice(games, size=min(3, len(games)), replace=False):
        available = []
        for ep in data.episodes(str(game)):
            nodes = sustained_damage_nodes(ep["obs"])
            if len(nodes):
                available.append((ep, nodes))
        if available:
            ep, nodes = available[int(rng.integers(len(available)))]
            start = int(rng.choice(nodes)) // config.window * config.window
            end = min(start + config.window, len(ep["obs"]))
            nodes = nodes[(nodes >= start) & (nodes < end)]
            nodes = np.sort(rng.choice(nodes, min(len(nodes), config.max_nodes), replace=False))
            source = dict(game=str(game), seat=ep["seat"], phase=ep["phase"], indices=nodes.tolist())
            return PressureChurnBatch(config, ep["obs"][:end], start, nodes, source, reference)
    return None


class PressureChurnBatch(TeacherChurnBatch):
    """Use the frozen BC attack mass on exactly the same causal history."""

    def __init__(self, config, observations, start, indices, source, reference):
        super().__init__(config, observations, start, indices, None, source)
        self.reference = reference

    def _attack_mass(self, policy):
        return self._logits(policy).exp()[:, self.attacks].sum(dim=1)

    @torch.no_grad()
    def begin(self, policy):
        if self.baseline is not None or self.reference is policy or self.reference.device != policy.device:
            raise ValueError("A distinct frozen BC policy on the same device is required")
        self.obs = torch.as_tensor(self.observations, device=policy.device)
        self.starts = self.obs.new_zeros(len(self.obs))
        self.starts[0] = 1
        self.attacks = torch.as_tensor(HAS_ATTACK, device=policy.device)
        self.baseline = self._attack_mass(self.reference)
        self.before = self._attack_mass(policy)

    def _excess_weight(self, policy):
        excess = (self._attack_mass(policy) - self.baseline - self.config.margin).relu()
        weight = (excess.detach() / self.config.full_weight_excess).clamp(max=1.)
        return excess, weight

    def loss(self, policy):
        excess, weight = self._excess_weight(policy)
        # The common PPO hook multiplies this by the configured weight cap.
        return (excess * weight).mean()

    @torch.no_grad()
    def audit(self, policy):
        after = self._attack_mass(policy)
        excess = (after - self.baseline - self.config.margin).relu()
        weight = (excess / self.config.full_weight_excess).clamp(max=1.) * self.config.coefficient
        return dict(self.source, sampled=len(self.indices), protected=len(self.indices),
                    violations=int((excess > 1e-6).sum()), reference_attack_mass=self.baseline.mean().item(),
                    pre_ppo_attack_mass=self.before.mean().item(), post_ppo_attack_mass=after.mean().item(),
                    max_excess=excess.max().item(), mean_effective_weight=weight.mean().item())
