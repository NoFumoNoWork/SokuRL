"""Causal opponent guard-spirit credit from existing native combat events.

Only confirmed learner attacks on a guarding opponent earn provisional credit.
Recovery, a confirmed empty 623B, and round settlement remove unearned credit.
An observed native guard crush settles that credit and earns a separate bonus.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class GuardCreditConfig:
    crush_bonus: float = 0.05
    chip_fraction: float = 0.05

    def __post_init__(self):
        if not 0 < self.crush_bonus <= 0.1 or not 0 < self.chip_fraction <= 0.1:
            raise ValueError('Bounded positive guard credit parameters required')

    @property
    def per_spirit(self):
        return self.crush_bonus * self.chip_fraction / 200.


class GuardSpiritCredit:
    def __init__(self, config=GuardCreditConfig()):
        self.config = config
        self.clear()

    def clear(self):
        self.previous_spirit = self.previous_max = None
        self.previous_action = None
        self.pending = 0.
        self.credit = self.recovery_debit = self.whiff_debit = 0.
        self.terminal_debit = self.bonus = self.settled = 0.
        self.block_spirit = self.crushes = self.empty_623b = 0
        self.in_623b = self.contact_623b = False

    def step(self, *, spirit, maximum, action, opponent_action,
             events, learner_seat, terminal=False):
        if not 0 <= spirit <= maximum <= 1000:
            raise ValueError('Opponent available spirit/cap outside known range')
        if learner_seat not in (0, 1):
            raise ValueError('Learner seat must be native P1 or P2')
        if self.previous_spirit is None:
            self.previous_spirit, self.previous_max, self.previous_action = spirit, maximum, action
            if terminal:
                summary = self.summary()
                self.clear()
                return 0., summary
            return 0., None

        delta = 0.
        blocked_loss = 0
        saw_block = False
        for event in events:
            if event.get('attacker_seat') != learner_seat:
                continue
            if (event.get('kind') == 'ACTION_TRANSITION'
                    and event.get('action_after') == 520
                    and event.get('command_combination_before') == 514
                    and event.get('accepted')):
                self.in_623b, self.contact_623b = True, False
            if (event.get('defender_seat') != 1-learner_seat
                    or event.get('hit_or_block') not in ('BLOCK', 'HIT')):
                continue
            if self.in_623b and event.get('source_action') == 520:
                self.contact_623b = True
            if event['hit_or_block'] != 'BLOCK':
                continue
            saw_block = True
            before, after = event.get('spirit_before'), event.get('spirit_after')
            if before is None or after is None:
                raise ValueError('Confirmed block requires existing spirit event values')
            # A signed negative transport marks crush; credit only available spirit.
            before = max(0, before-65536 if before >= 32768 else before)
            after = max(0, after-65536 if after >= 32768 else after)
            blocked_loss += max(0, before-after)
        earned = blocked_loss * self.config.per_spirit
        self.pending += earned
        self.credit += earned
        self.block_spirit += blocked_loss
        delta += earned

        crushed = (maximum < self.previous_max and opponent_action in (143, 145)
                   and saw_block)
        if crushed:
            self.settled += self.pending
            self.pending = 0.
            reward = (self.previous_max-maximum) / 200. * self.config.crush_bonus
            self.bonus += reward
            self.crushes += 1
            delta += reward
        else:
            # The native frame may contain both a block loss and recovery.
            # Separate those flows instead of using the net spirit delta.
            recovery = max(0, spirit-self.previous_spirit+blocked_loss)
            debit = min(self.pending, recovery*self.config.per_spirit)
            self.pending -= debit
            self.recovery_debit += debit
            delta -= debit

        if self.in_623b and self.previous_action == 520 and action != 520:
            if not self.contact_623b:
                self.empty_623b += 1
                self.whiff_debit += self.pending
                delta -= self.pending
                self.pending = 0.
            self.in_623b = self.contact_623b = False
        if terminal:
            self.terminal_debit += self.pending
            delta -= self.pending
            self.pending = 0.
        self.previous_spirit, self.previous_max, self.previous_action = spirit, maximum, action
        if terminal:
            summary = self.summary()
            self.clear()
            return delta, summary
        return delta, None

    def summary(self):
        return dict(confirmed_block_spirit=self.block_spirit,
                    provisional_credit=self.credit,
                    recovery_debit=self.recovery_debit,
                    empty_623b_debit=self.whiff_debit,
                    terminal_debit=self.terminal_debit,
                    guard_crush_bonus=self.bonus,
                    settled_credit=self.settled,
                    guard_crushes=self.crushes, empty_623b=self.empty_623b,
                    outstanding=self.pending,
                    reward_total=self.credit-self.recovery_debit-self.whiff_debit
                    -self.terminal_debit+self.bonus)
