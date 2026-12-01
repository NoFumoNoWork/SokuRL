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


class GuardContactCredit:
    """Opt-in contact-gap settlement of confirmed blocked spirit damage.

    The 75/90/120-frame fractions are cumulative. A renewed block contact
    resets the gap clock while retaining the current pressure campaign. A
    native guard crush refunds all temporary deductions in that campaign.
    """

    STAGES = ((75, .5), (90, 1.), (120, 1.2))

    def __init__(self, config=GuardCreditConfig()):
        self.config = config
        self.clear()

    def clear(self):
        self.previous_max = None
        self.previous_frame = None
        self.last_contact_frame = None
        self.pending = self.withheld = 0.
        self.credit = self.gap_debit = self.refund = self.bonus = 0.
        self.block_spirit = self.block_contacts = self.crushes = self.closed_gaps = 0

    def step(self, *, frame, spirit, maximum, action, opponent_action,
             events, learner_seat, terminal=False):
        if type(frame) is not int or frame < 0 or (self.previous_frame is not None
                                                   and frame <= self.previous_frame):
            raise ValueError('Contact credit requires increasing native round frames')
        if not 0 <= spirit <= maximum <= 1000:
            raise ValueError('Opponent available spirit/cap outside known range')
        if learner_seat not in (0, 1):
            raise ValueError('Learner seat must be native P1 or P2')
        if self.previous_max is None:
            self.previous_max, self.previous_frame = maximum, frame
            if terminal:
                summary = self.summary()
                self.clear()
                return 0., summary
            return 0., None

        blocked_loss = 0
        saw_block = False
        for event in events:
            if (event.get('attacker_seat') != learner_seat
                    or event.get('defender_seat') != 1-learner_seat
                    or event.get('hit_or_block') != 'BLOCK'):
                continue
            saw_block = True
            before, after = event.get('spirit_before'), event.get('spirit_after')
            if before is None or after is None:
                raise ValueError('Confirmed block requires existing spirit event values')
            before = max(0, before-65536 if before >= 32768 else before)
            after = max(0, after-65536 if after >= 32768 else after)
            blocked_loss += max(0, before-after)

        earned = blocked_loss*self.config.per_spirit
        self.credit += earned
        self.block_spirit += blocked_loss
        delta = earned
        if saw_block:
            self.block_contacts += 1
            self.pending += earned
            self.last_contact_frame = frame

        crushed = (maximum < self.previous_max and opponent_action in (143, 145)
                   and saw_block)
        if crushed:
            delta += self.withheld
            self.refund += self.withheld
            self.withheld = 0.
            reward = (self.previous_max-maximum)/200.*self.config.crush_bonus
            delta += reward
            self.bonus += reward
            self.crushes += 1
            self.pending = 0.
            self.last_contact_frame = None
        elif self.last_contact_frame is not None and not saw_block:
            gap = frame-self.last_contact_frame
            target = 0.
            for threshold, fraction in self.STAGES:
                if gap >= threshold:
                    target = fraction*self.pending
            # A new block can increase pending without erasing an earlier debit.
            charge = max(0., target-self.withheld)
            self.withheld += charge
            self.gap_debit += charge
            delta -= charge
            if gap >= self.STAGES[-1][0]:
                self.closed_gaps += 1
                self.pending = self.withheld = 0.
                self.last_contact_frame = None

        if terminal:
            # The round result owns success/failure; close any unfinished
            # provisional pressure campaign without carrying it across rounds.
            charge = max(0., 1.2*self.pending-self.withheld)
            self.gap_debit += charge
            delta -= charge
            self.pending = self.withheld = 0.
            self.last_contact_frame = None
        self.previous_max, self.previous_frame = maximum, frame
        if terminal:
            summary = self.summary()
            self.clear()
            return delta, summary
        return delta, None

    def summary(self):
        return dict(confirmed_block_spirit=self.block_spirit,
                    confirmed_block_contacts=self.block_contacts,
                    provisional_credit=self.credit, contact_gap_debit=self.gap_debit,
                    crush_refund=self.refund, guard_crush_bonus=self.bonus,
                    guard_crushes=self.crushes, closed_contact_gaps=self.closed_gaps,
                    outstanding=self.pending, reward_total=self.credit-self.gap_debit
                    +self.refund+self.bonus)


class ThresholdGuardCredit:
    """Revoke outstanding chip credit after more than 50 spirit regenerates in a gap."""

    threshold = 200
    recovery_tolerance = 50

    def __init__(self, config=GuardCreditConfig()):
        self.config = config
        self.per_attack = self.threshold * config.per_spirit
        self.clear()

    def clear(self):
        self.previous_spirit = self.previous_max = None
        self.attack_losses = {}
        self.gap_recovery = 0
        self.outstanding_count = self.awards = self.revoked = 0
        self.block_spirit = self.contacts = self.crushes = 0
        self.bonus = 0.

    def record_recovery(self, rise):
        self.gap_recovery += max(0, rise)
        if self.gap_recovery > self.recovery_tolerance:
            self.revoked += self.outstanding_count
            self.outstanding_count = 0

    def step(self, *, spirit, maximum, action, opponent_action, events, learner_seat, terminal=False,
             reward_contacts=True):
        if not 0 <= spirit <= maximum <= 1000 or learner_seat not in (0, 1):
            raise ValueError('Invalid opponent spirit or learner seat')
        level = self.previous_spirit
        previous_revoked, previous_awards, previous_bonus = self.revoked, self.awards, self.bonus
        crush_state = (self.previous_max is not None and maximum < self.previous_max
                       and opponent_action in (143, 145))
        blocked = False
        for e in events:
            if (e.get('hit_or_block') != 'BLOCK' or e.get('attacker_seat') != learner_seat
                    or e.get('defender_seat') != 1-learner_seat):
                continue
            before, after = (max(0, v-65536 if v >= 32768 else v)
                             for v in (e['spirit_before'], e['spirit_after']))
            if level is not None:
                self.record_recovery(before-level)
            loss = before if crush_state and after > before else max(0, before-after)
            if loss and reward_contacts:
                self.gap_recovery = 0
            level = after
            blocked = True
            if not reward_contacts:
                continue
            self.block_spirit += loss
            self.contacts += 1
            instance = e.get('attack_instance')
            if instance and loss:
                old = self.attack_losses.get(instance, 0)
                self.attack_losses[instance] = old + loss
                if old <= self.threshold < old + loss:
                    self.awards += 1
                    self.outstanding_count += 1
        if crush_state and blocked:
            if reward_contacts:
                self.bonus += (self.previous_max-maximum)/200 * self.config.crush_bonus
                self.crushes += 1
        elif level is not None:
            self.record_recovery(spirit-level)
        self.previous_spirit, self.previous_max = spirit, maximum
        delta = ((self.awards-previous_awards - (self.revoked-previous_revoked))*self.per_attack
                 + self.bonus-previous_bonus)
        if not terminal:
            return delta, None
        summary = dict(confirmed_block_spirit=self.block_spirit, confirmed_block_contacts=self.contacts,
                       qualifying_attacks=self.awards, revoked_awards=self.revoked,
                       provisional_credit=self.awards*self.per_attack, recovery_debit=self.revoked*self.per_attack,
                       guard_crush_bonus=self.bonus, guard_crushes=self.crushes,
                       reward_total=self.outstanding_count*self.per_attack+self.bonus)
        self.clear()
        return delta, summary
