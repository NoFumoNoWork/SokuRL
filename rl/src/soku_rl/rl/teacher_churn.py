"""One-sided policy churn protection on recorded GodAI decisions."""
from dataclasses import dataclass

import numpy as np
import torch

from .recurrent_action63 import causal_actor_distribution


@dataclass(frozen=True)
class TeacherChurnConfig:
    coefficient: float = 0.0
    log_mass_margin: float = 0.0
    window: int = 128
    max_nodes: int = 16

    def __post_init__(self):
        if (not np.isfinite(self.coefficient) or self.coefficient < 0
                or not np.isfinite(self.log_mass_margin) or self.log_mass_margin < 0
                or self.window <= 0 or self.max_nodes <= 0):
            raise ValueError("Invalid teacher churn configuration")


def sample_teacher_churn(data, config, seed, rollout_start):
    """Draw a bounded chronological window from the admitted training split."""
    games = sorted(data.train)
    if not games or set(games).intersection(data.validation):
        raise ValueError("Separate teacher churn training split required")
    rng = np.random.default_rng(np.random.SeedSequence([seed, rollout_start, 0x43485552]))
    game = games[int(rng.integers(len(games)))]
    # Source game episodes are enumerated in a fixed order. Reservoir sampling
    # keeps only one eligible episode while giving each an equal chance.
    episode = None
    count = 0
    for candidate in data.episodes(game):
        if candidate["valid"].any():
            count += 1
            if rng.integers(count) == 0:
                episode = candidate
    if episode is None:
        return None
    valid = np.flatnonzero(episode["valid"])
    center = int(rng.choice(valid))
    start = center // config.window * config.window
    end = min(start + config.window, len(episode["obs"]))
    nodes = valid[(valid >= start) & (valid < end)]
    nodes = np.sort(rng.choice(nodes, min(len(nodes), config.max_nodes), replace=False))
    source = dict(game=game, seat=episode["seat"], phase=episode["phase"], indices=nodes.tolist())
    return TeacherChurnBatch(config, episode["obs"][:end], start, nodes,
                             episode["acceptable_actions"][nodes], source)


class TeacherChurnBatch:
    """Protect the student's own prior teacher-set mass on agreed decisions."""

    def __init__(self, config, observations, start, indices, teacher_sets, source):
        self.config = config
        self.observations = observations
        self.start = start
        self.indices = indices
        self.teacher_sets = teacher_sets
        self.source = source
        self.baseline = None

    def _logits(self, policy):
        # Each policy evaluation rebuilds its own recurrent state. Truncate
        # gradients at the window boundary, while retaining the real prefix.
        training = policy.training
        policy.set_training_mode(False)
        try:
            state = tuple(self.obs.new_zeros((1, 1, policy.lstm_actor.hidden_size)) for _ in range(2))
            if self.start:
                with torch.no_grad():
                    _, state = causal_actor_distribution(
                        policy, self.obs[:self.start], state, self.starts[:self.start])
            dist, _ = causal_actor_distribution(
                policy, self.obs[self.start:], state, self.starts[self.start:])
            return dist.distribution.logits[self.indices - self.start]
        finally:
            policy.set_training_mode(training)

    @staticmethod
    def _log_mass(logits, targets):
        return torch.logsumexp(logits.masked_fill(~targets, -torch.inf), dim=-1)

    @torch.no_grad()
    def begin(self, policy):
        if self.baseline is not None:
            raise RuntimeError("Teacher churn batch already used")
        self.obs = torch.as_tensor(self.observations, device=policy.device)
        self.starts = self.obs.new_zeros(len(self.obs))
        self.starts[0] = 1
        self.targets = torch.as_tensor(self.teacher_sets, device=policy.device)
        if (self.targets.dtype != torch.bool or self.targets.shape != (len(self.indices), 63)
                or not self.targets.any(dim=1).all()
                or (self.targets & ~policy.action_masks(self.obs[self.indices])).any()):
            raise ValueError("Trusted legal teacher action sets required for churn")
        logits = self._logits(policy)
        self.agreed = self.targets.gather(1, logits.argmax(dim=1, keepdim=True)).flatten()
        self.baseline = self._log_mass(logits[self.agreed], self.targets[self.agreed])

    def loss(self, policy):
        if self.baseline is None:
            raise RuntimeError("Capture pre-PPO teacher churn baseline first")
        if not len(self.baseline):
            return None
        logits = self._logits(policy)[self.agreed]
        drop = self.baseline - self._log_mass(logits, self.targets[self.agreed])
        return (drop - self.config.log_mass_margin).relu().mean()

    @torch.no_grad()
    def audit(self, policy):
        report = dict(self.source, sampled=len(self.indices), protected=len(self.baseline))
        if len(self.baseline):
            logits = self._logits(policy)[self.agreed]
            targets = self.targets[self.agreed]
            after = self._log_mass(logits, targets)
            drop = self.baseline - after
            report.update(mean_mass_before=self.baseline.exp().mean().item(),
                          mean_mass_after=after.exp().mean().item(),
                          max_log_mass_drop=drop.clamp_min(0).max().item(),
                          violations=int((drop > self.config.log_mass_margin + 1e-6).sum()),
                          changed_to_non_teacher=int((~targets.gather(
                              1, logits.argmax(dim=1, keepdim=True))).sum()))
        return report
