"""On-policy, mutually exclusive frozen policy targets for the corner-break task."""

from collections import Counter

import torch
from stable_baselines3.common.callbacks import BaseCallback


PHASES = ('setup', 'break', 'damage')


class RolloutReference(BaseCallback):
    """Freeze targets on the actual recurrent decisions, then align them to PPO minibatches."""

    def __init__(self, raw, teachers, coefficient):
        super().__init__()
        self.raw = raw
        self.teachers = teachers
        self.coefficient = coefficient
        # Teacher recurrence is independent of the learner, the active phase,
        # PPO rollout boundaries and reindexing when a physical lane retires.
        self.history = {phase: {} for phase in self.teachers}

    def teacher_view(self, observations):
        return observations

    def _on_rollout_start(self):
        buffer = self.model.rollout_buffer
        buffer.include_rollout_indices = True
        self.targets = torch.zeros(buffer.n_envs, buffer.buffer_size, self.model.action_space.n)
        self.routes = torch.full((buffer.n_envs, buffer.buffer_size), -1, dtype=torch.long)
        self.sampled = Counter()
        self.loss_rows = Counter()
        self.kl_sum = Counter()
        self.decision_phases = self.phases()

    @torch.no_grad()
    def record(self, observations, starts, position):
        slots = self.raw.slots
        routes = torch.tensor([self.phase_names.index(phase) for phase in self.decision_phases])
        if (self.routes[:, position] >= 0).any():
            raise RuntimeError('Repeated phase-reference rollout position')
        self.routes[:, position] = routes
        self.sampled.update(self.decision_phases)
        observations = self.teacher_view(observations)
        self._record_targets(observations, starts, position, slots, routes)

    @torch.no_grad()
    def _record_targets(self, observations, starts, position, slots, routes):
        for phase, teacher in self.teachers.items():
            states = self.history[phase]
            initials = []
            for lane, slot in enumerate(slots):
                if bool(starts[lane]):
                    states[slot] = tuple(observations.new_zeros(teacher.lstm_hidden_state_shape)
                                         for _ in range(2))
                initials.append(states[slot])
            previous = tuple(torch.cat(parts, dim=1) for parts in zip(*initials, strict=True))
            distribution, following = teacher.get_distribution(observations, previous, starts)
            for lane, slot in enumerate(slots):
                states[slot] = tuple(t[:, lane:lane + 1].clone() for t in following)
            active = self.teacher_rows(phase, routes)
            self.targets[active, position] = distribution.distribution.probs[active]

    def teacher_rows(self, name, routes):
        return routes == self.phase_names.index(name)

    def _on_step(self):
        # SB3 invokes this after env.step and before buffer.add. The saved
        # phases belong to obs_tensor, before the sampled action was applied.
        self.record(self.locals['obs_tensor'], self.locals['episode_starts'],
                    self.model.rollout_buffer.pos)
        self.decision_phases = self.phases()
        return True

    def prepare_loss(self, device):
        """Move a completed rollout once, after any pending teacher work has drained.

        Teacher history remains on the sampling device. The next rollout allocates
        fresh CPU targets and routes in _on_rollout_start.
        """
        self.targets = self.targets.to(device)
        self.routes = self.routes.to(device)

    def loss(self, sample, student, actor_mask):
        ids = sample.rollout_indices
        routes = self.routes.flatten()[ids]
        if (routes[sample.mask.bool()] < 0).any():
            raise RuntimeError('Missing phase for a real PPO rollout decision')
        targets = self.targets.flatten(0, 1)[ids]
        choices = (student.probs > 0).sum(dim=1) > 1
        loss = student.probs.new_zeros(())
        for phase in self.teachers:
            active = actor_mask & choices & self.teacher_rows(phase, routes)
            if not active.any():
                continue
            y = targets[active]
            # Illegal actions carry zero probability. Remove their -inf logits
            # before multiplication so the forward KL has finite gradients.
            log_p = student.logits[active].masked_fill(y == 0, 0.)
            kl = (torch.special.xlogy(y, y) - y * log_p).sum(dim=1)
            loss = loss + self.coefficient * kl.mean()
            self.kl_sum[phase] += kl.detach().sum().item()
            for route, count in zip(*routes[active].unique(return_counts=True)):
                self.loss_rows[self.phase_names[int(route)]] += int(count)
        return loss


class CornerPhaseReference(RolloutReference):
    phase_names = PHASES

    def __init__(self, raw, before, after, coefficient):
        super().__init__(raw, {'break': before, 'damage': after}, coefficient)

    def phases(self):
        return [self.raw.world.batch.corner_tasks[slot].phase for slot in self.raw.slots]

    def summary(self):
        return dict(coefficient=self.coefficient,
                    sampled_decisions={phase: self.sampled[phase] for phase in PHASES},
                    actor_loss_rows={phase: self.loss_rows[phase] for phase in self.teachers},
                    kl_sum={phase: self.kl_sum[phase] for phase in self.teachers})
