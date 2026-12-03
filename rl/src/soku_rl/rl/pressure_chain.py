"""Segment confirmed guard pressure for delayed PPO credit."""

from .corner_break_task import BLOCKS, find_crush_block
from .passive_corner_credit import available_spirit


class PressureChain:
    """A round-local ledger. Each observe call publishes a new ordered frame trace."""

    threshold = 200
    recovery_tolerance = 50
    gap_penalty = .0025
    break_bonus = .05

    def __init__(self, seat):
        if seat not in (0, 1):
            raise ValueError('Invalid learner seat')
        self.learner_seat = seat
        self.previous_spirit = self.previous_max = None
        self.trace = []
        self.loss = self.recovery = 0
        self.passive_frames = self.contacts = self.block_spirit = 0
        self.breaks = self.gaps = self.hits = 0
        self.penalized = self.vested = 0

    def prime(self, raw):
        self.trace = []
        self.loss = self.recovery = 0
        opponent = raw.p2 if self.learner_seat == 0 else raw.p1
        self.previous_spirit = int(available_spirit(opponent.spirit))
        self.previous_max = int(opponent.maxSpirit)

    def _finish(self, kind):
        large = self.loss > self.threshold
        reward = 0.
        if kind == 'break':
            self.breaks += 1
            self.vested += int(large)
            reward = self.break_bonus
        elif kind == 'gap':
            self.gaps += 1
            if large:
                self.penalized += 1
                reward = -self.gap_penalty
        else:
            self.hits += 1
        self.trace.append(dict(kind=kind, reward=reward))
        self.loss = self.recovery = 0

    def _advance(self, spirit):
        # A contact can arrive on the very frame that closes the previous gap.
        if self.loss and self.previous_spirit is not None:
            self.recovery += max(0, spirit - self.previous_spirit)
            if self.recovery > self.recovery_tolerance:
                self._finish('gap')
        self.previous_spirit = spirit

    def observe(self, raw, events, passive_control):
        if not passive_control:
            self.prime(raw)
            return 0.
        self.trace = []
        if events is None:
            raise ValueError('Pressure chains require the native combat event stream')
        self.passive_frames += 1
        seat = self.learner_seat
        opponent = raw.p2 if seat == 0 else raw.p1
        maximum = int(opponent.maxSpirit)
        crush = (find_crush_block(events, seat, self.previous_max, maximum, int(opponent.actionId))
                 if self.previous_max is not None else None)
        for index, event in enumerate(events):
            if event.get('attacker_seat') != seat or event.get('defender_seat') != 1 - seat:
                continue
            if (event['kind'] == 'HIT_RESOLUTION' and event.get('hit_or_block') in ('HIT', 'ARMOR')
                    and self.loss and event['hp_before'] > max(0, event['hp_after'])):
                self._finish('hit')
                continue
            if event['kind'] not in BLOCKS or event.get('hit_or_block') != 'BLOCK':
                continue
            self.contacts += 1
            before = int(available_spirit(event['spirit_before']))
            after = int(available_spirit(event['spirit_after']))
            self._advance(before)
            loss = before if index == crush and after > before else max(0, before - after)
            if loss:
                self.loss += loss
                self.block_spirit += loss
                self.recovery = 0
                instance = event.get('attack_instance')
                self.trace.append(dict(kind='loss', instance=int(instance) if instance else None, loss=loss))
            self.previous_spirit = after
            if index == crush:
                self._finish('break')
        self._advance(int(available_spirit(opponent.spirit)))
        self.previous_max = maximum
        return sum((row['reward'] for row in self.trace if row['kind'] != 'loss'), 0.)

    def summary(self):
        # Legacy award counters count large chains in this mode. A damaging hit
        # closes a chain neutrally and is accounted for separately in the HP ledger.
        pending = int(self.loss > self.threshold)
        penalty = self.penalized * self.gap_penalty
        bonus = self.breaks * self.break_bonus
        return dict(passive_frames=self.passive_frames, gate_frames=self.passive_frames,
                    confirmed_block_contacts=self.contacts, confirmed_block_spirit=self.block_spirit,
                    qualifying_attacks=self.vested + self.penalized + pending,
                    revoked_awards=self.penalized, vested_awards=self.vested, outstanding_awards=pending,
                    provisional_credit=0., vested_credit=0., recovery_debit=penalty,
                    guard_crushes=self.breaks, guard_crush_bonus=bonus, reward_total=bonus - penalty,
                    pressure_gaps=self.gaps, pressure_hits=self.hits, pending_spirit=self.loss)
