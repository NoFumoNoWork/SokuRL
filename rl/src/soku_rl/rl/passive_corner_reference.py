"""Training-only masked-teacher KL on naturally reached, defended passive corners."""

import torch

from .corner_break_task import BLOCKS, find_crush_block
from .corner_phase_reference import RolloutReference
from .danger_contract import FIGHTER_WIDTH
from .passive_corner_credit import in_corner_range
from .target_card_view import MASKED_OPPONENT_HP, OPPONENT_HP_INDEX


def corner_site(learner, opponent):
    if not in_corner_range(float(learner.x), float(opponent.x)):
        return 'passive_outside'
    if int(opponent.input.horizontalAxis) * int(opponent.facing) >= 0:
        return 'passive_no_back'
    return 'left' if opponent.x <= 100 else 'right'


class ReferenceGate:
    """Track native frames already received by the BO3 accounting hook."""

    def __init__(self, seat):
        self.seat = seat
        self.previous_max = None
        self.post_break = False

    def observe(self, native, events, round_started):
        learner, opponent = (native.p1, native.p2) if self.seat == 0 else (native.p2, native.p1)
        maximum = int(opponent.maxSpirit)
        if round_started or native.frameId == 0 or self.previous_max is None:
            self.post_break = False
        elif find_crush_block(events, self.seat, self.previous_max, maximum, int(opponent.actionId)) is not None:
            self.post_break = True
        elif self.post_break and any(e['kind'] in BLOCKS and e.get('hit_or_block') == 'BLOCK'
                                     and e.get('attacker_seat') == self.seat
                                     and e.get('defender_seat') == 1-self.seat for e in events):
            self.post_break = False
        self.previous_max = maximum
        self.frame = int(native.frameId)
        self.site = 'post_break' if self.post_break else corner_site(learner, opponent)


class PassiveCornerReference(RolloutReference):
    phase_names = ('god', 'passive_outside', 'passive_no_back', 'post_break', 'left', 'right')

    def __init__(self, raw, teacher, sites, coefficient):
        super().__init__(raw, {'pressure': teacher}, coefficient)
        self.sites = sites
        self.passive_control = raw.world.passive_controls_observation

    def _on_rollout_start(self):
        self.mask_changed_rows = 0
        super()._on_rollout_start()

    def phases(self):
        # Snapshot alongside the upcoming student observation. The next callback
        # runs after env.step, when some lanes may already be in a new BO3.
        self.decision_frames = [self.sites[slot].frame for slot in self.raw.slots]
        return [self.sites[slot].site if self.passive_control(slot) else 'god'
                for slot in self.raw.slots]

    def teacher_view(self, observations):
        frames = observations[:, 8 + 2 * FIGHTER_WIDTH]
        if not torch.equal(frames, frames.new_tensor(self.decision_frames)):
            raise RuntimeError('Passive reference gate does not match the student decision frame')
        self.mask_changed_rows += int((observations[:, OPPONENT_HP_INDEX] != MASKED_OPPONENT_HP).sum())
        masked = observations.clone()
        masked[:, OPPONENT_HP_INDEX] = MASKED_OPPONENT_HP
        return masked

    def teacher_rows(self, name, routes):
        return (routes == self.phase_names.index('left')) | (routes == self.phase_names.index('right'))

    def summary(self):
        walls = {wall: self.sampled[wall] for wall in ('left', 'right')}
        loss_walls = {wall: self.loss_rows[wall] for wall in walls}
        sampled = {phase: self.sampled[phase] for phase in ('god', 'passive_outside', 'passive_no_back', 'post_break')}
        return dict(coefficient=self.coefficient, sampled_decisions=dict(sampled, active=sum(walls.values())),
                    active_walls=walls, loss_walls=loss_walls, actor_loss_rows=sum(loss_walls.values()),
                    kl_sum=self.kl_sum['pressure'], mask_changed_rows=self.mask_changed_rows)
