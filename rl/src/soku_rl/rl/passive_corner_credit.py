"""Settle passive guard pressure on a confirmed break or interrupted pressure."""
from .corner_break_task import BLOCKS, CRUSH_ACTIONS, find_crush_block
from .guard_spirit_credit import ThresholdGuardCredit
from .pressure_signed import signed_spirit


def block_chip_hp(events, learner_seat):
    """Return HP removed by resolved blocks against the learner's opponent."""
    return sum(
        max(0, max(0, event['hp_before']) - max(0, event['hp_after']))
        for event in events
        if event['kind'] in BLOCKS and event.get('hit_or_block') == 'BLOCK'
        and event['attacker_seat'] == learner_seat and event['defender_seat'] == 1 - learner_seat
    )


def opponent_at_wall(opponent_x):
    return min(opponent_x, 1280 - opponent_x) <= 100


def in_corner_range(learner_x, opponent_x):
    """Close-range condition for the teacher and opponent HP mask."""
    return opponent_at_wall(opponent_x) and abs(learner_x - opponent_x) <= 160


def available_spirit(raw):
    """Clamp depleted spirit from either the signed snapshot or its uint16 word."""
    if -32768 <= raw < 0:
        raw += 65536
    return max(0, signed_spirit(raw))


class PassiveCornerCredit:
    def __init__(self, learner_seat):
        self.learner_seat = learner_seat
        self.guard = ThresholdGuardCredit()
        self.passive_frames = self.vested = 0

    def prime(self, raw):
        opponent = raw.p2 if self.learner_seat == 0 else raw.p1
        self.guard.previous_spirit = available_spirit(opponent.spirit)
        self.guard.previous_max = int(opponent.maxSpirit)

    def observe(self, raw, events, passive_control):
        if events is None:
            raise ValueError('Passive guard credit requires the native combat event stream')
        opponent = raw.p2 if self.learner_seat == 0 else raw.p1
        if not passive_control:
            self.prime(raw)
            return 0.
        self.passive_frames += 1
        maximum, action = int(opponent.maxSpirit), int(opponent.actionId)
        crush = (find_crush_block(events, self.learner_seat, self.guard.previous_max, maximum, action)
                 if self.guard.previous_max is not None else None)
        contacts = events if crush is None else events[:crush + 1]
        blocks = [e for e in contacts if e['kind'] in BLOCKS]
        # Reuse attack grouping and recovery detection. Only pay for a
        # completed break, so an isolated shot never emits an early bonus.
        revoked_before = self.guard.revoked
        self.guard.step(spirit=available_spirit(opponent.spirit), maximum=maximum, action=0,
                        opponent_action=CRUSH_ACTIONS[0] if crush is not None else 0,
                        events=blocks, learner_seat=self.learner_seat)
        delta = -(self.guard.revoked - revoked_before) * self.guard.per_attack
        if crush is not None:
            pending = self.guard.outstanding_count
            self.vested += pending
            self.guard.outstanding_count = 0
            delta += self.guard.config.crush_bonus + pending * self.guard.per_attack
        return delta

    def summary(self):
        g = self.guard
        paid = self.vested * g.per_attack
        return dict(passive_frames=self.passive_frames, gate_frames=self.passive_frames,
                    confirmed_block_contacts=g.contacts, confirmed_block_spirit=g.block_spirit,
                    qualifying_attacks=g.awards, revoked_awards=g.revoked, guard_crushes=g.crushes,
                    vested_awards=self.vested, outstanding_awards=g.outstanding_count,
                    # Legacy report readers sum this field as actual positive spirit reward.
                    provisional_credit=paid, vested_credit=paid, recovery_debit=g.revoked*g.per_attack,
                    guard_crush_bonus=g.crushes*g.config.crush_bonus,
                    reward_total=paid-g.revoked*g.per_attack+g.crushes*g.config.crush_bonus)
