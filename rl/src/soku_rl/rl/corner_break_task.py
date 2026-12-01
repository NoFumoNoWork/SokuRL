"""Per-episode accounting for the full-spirit corner guard-break task."""

from .guard_spirit_credit import ThresholdGuardCredit


CRUSH_ACTIONS = (143, 145)
BLOCKS = ('BLOCK_HIGH_RESOLUTION', 'BLOCK_LOW_RESOLUTION')
PHASE_FRAMES = 600
HP_SCALE = 10000


def find_crush_block(events, learner_seat, previous_max, maximum, opponent_action):
    if maximum >= previous_max:
        return None
    # A later same-frame hit can already have moved the defender out of crush.
    blocks = []
    crush_visible = opponent_action in CRUSH_ACTIONS
    for index, event in enumerate(events):
        if (event.get('attacker_seat') != learner_seat
                or event.get('defender_seat') != 1 - learner_seat):
            continue
        if event['kind'] in BLOCKS and event.get('hit_or_block') == 'BLOCK':
            blocks.append(index)
            crush_visible |= event.get('defender_action_after') in CRUSH_ACTIONS
        elif event['kind'] == 'HIT_RESOLUTION' and blocks:
            crush_visible |= event.get('defender_action_before') in CRUSH_ACTIONS
    if not crush_visible or not blocks:
        return None
    if len(blocks) == 1:
        return blocks[0]
    # The resolver can report a guard action even when the final snapshot shows
    # crush. A refill to the new cap or signed spirit depletion identifies the
    # triggering settlement in a multi-contact frame.
    candidates = [i for i in blocks
                  if events[i].get('defender_action_after') in CRUSH_ACTIONS
                  or events[i]['spirit_after'] > events[i]['spirit_before']
                  or events[i]['spirit_after'] <= 0]
    if len(candidates) != 1:
        raise ValueError('Cannot identify the breaking guard settlement within the frame')
    return candidates[0]


class CornerBreakTask:
    """Observe genuine battle frames, starting the two clocks at placement and first crush."""

    def __init__(self, learner_seat):
        if learner_seat not in (0, 1):
            raise ValueError('Invalid learner seat')
        self.learner_seat = learner_seat
        self.phase = 'setup'
        self.reason = None
        self.start_frame = self.end_frame = self.crush_frame = None
        self.last_frame = self.previous_hp = self.previous_max = None
        self.guard = ThresholdGuardCredit()
        self.guard_reward = 0.
        self.damage_hp = self.additional_crushes = 0
        self.first_combo_hits = self.first_combo_hp = 0
        self._awaiting_crush_hit = False
        self._combo_active = False

    @property
    def done(self):
        return self.phase == 'done'

    def _learner_contact(self, event):
        return (event.get('attacker_seat') == self.learner_seat
                and event.get('defender_seat') == 1 - self.learner_seat)

    def _record_first_combo(self, events):
        for event in events:
            if not self._learner_contact(event) or event['kind'] != 'HIT_RESOLUTION':
                continue
            if event.get('hit_or_block') != 'HIT':
                continue
            if self._awaiting_crush_hit:
                self._awaiting_crush_hit = False
                self._combo_active = event.get('defender_action_before') in CRUSH_ACTIONS
            elif event.get('combo_count_at_damage') == 0:
                self._combo_active = False
            if self._combo_active:
                ordinal = self.first_combo_hits + 1
                if (event.get('combo_count_at_damage') != ordinal - 1
                        or event.get('combo_count_after') != ordinal
                        or not event.get('rate_read_count')):
                    raise ValueError('Missing native first-crush combo settlement evidence')
                self.first_combo_hits = ordinal
                self.first_combo_hp += max(0, event['hp_before']) - max(0, event['hp_after'])

    def observe(self, *, frame, ready, learner_hp, opponent_hp, spirit, maximum,
                opponent_action, events):
        """Return this frame's learner reward. End callers stop observation before synthetic KO."""
        if self.done:
            raise RuntimeError('Completed corner task received another frame')
        if self.phase == 'setup' and not ready:
            return 0.
        if events is None:
            raise ValueError('Corner task requires native combat events')
        if self.phase == 'setup':
            if (learner_hp, opponent_hp, spirit, maximum) != (10000, 10000, 1000, 1000):
                raise ValueError('Corner task placement requires full HP and full opponent spirit')
            self.start_frame = self.last_frame = frame
            self.previous_hp, self.previous_max = opponent_hp, maximum
            self.guard.step(spirit=spirit, maximum=maximum, action=0, opponent_action=opponent_action,
                            events=(), learner_seat=self.learner_seat)
            self.phase = 'break'
            return 0.
        if frame != self.last_frame + 1:
            raise ValueError(f'Corner task frame discontinuity {self.last_frame} -> {frame}')
        self.last_frame = frame
        crush = find_crush_block(events, self.learner_seat, self.previous_max, maximum, opponent_action)
        before_damage = self.damage_hp
        guard_delta = 0.
        if self.phase == 'break':
            guard_events = events if crush is None else events[:crush + 1]
            previous_balance = self.guard.outstanding_count
            self.guard.step(spirit=spirit, maximum=maximum, action=0,
                            opponent_action=opponent_action if crush is None else CRUSH_ACTIONS[0],
                            events=guard_events, learner_seat=self.learner_seat)
            guard_delta = (self.guard.outstanding_count - previous_balance) * self.guard.per_attack
            if crush is not None:
                self.phase = 'damage'
                self.crush_frame = frame
                guard_delta += self.guard.config.crush_bonus
                self._awaiting_crush_hit = True
                self._record_first_combo(events[crush + 1:])
                # This excludes both pre-break damage and the triggering block's chip.
                self.damage_hp += max(0, events[crush]['hp_after'] - max(0, opponent_hp))
            self.guard_reward += guard_delta
        else:
            self.damage_hp += max(0, self.previous_hp - max(0, opponent_hp))
            if crush is not None:
                self.additional_crushes += 1
                self._record_first_combo(events[:crush])
                self._awaiting_crush_hit = self._combo_active = False
            else:
                self._record_first_combo(events)
        if opponent_action not in CRUSH_ACTIONS:
            self._awaiting_crush_hit = False
        self.previous_hp, self.previous_max = max(0, opponent_hp), maximum
        if learner_hp <= 0 or opponent_hp <= 0:
            self.reason = 'learner_ko' if learner_hp <= 0 else 'opponent_ko'
        elif self.phase == 'break' and frame - self.start_frame == PHASE_FRAMES:
            self.reason = 'break_timeout'
        elif self.phase == 'damage' and frame - self.crush_frame == PHASE_FRAMES:
            self.reason = 'damage_timeout'
        if self.reason is not None:
            self.phase = 'done'
            self.end_frame = frame
        return guard_delta + (self.damage_hp - before_damage) / HP_SCALE

    def summary(self):
        last_break_frame = self.crush_frame if self.crush_frame is not None else self.last_frame
        return dict(phase=self.phase, reason=self.reason, start_frame=self.start_frame,
                    end_frame=self.end_frame, crush_frame=self.crush_frame,
                    break_elapsed_frames=(0 if self.start_frame is None else last_break_frame - self.start_frame),
                    damage_elapsed_frames=(0 if self.crush_frame is None else self.last_frame - self.crush_frame),
                    qualifying_attacks=self.guard.awards, revoked_awards=self.guard.revoked,
                    guard_reward=self.guard_reward, damage_hp=self.damage_hp,
                    damage_reward=self.damage_hp / HP_SCALE, first_combo_hits=self.first_combo_hits,
                    first_combo_hp=self.first_combo_hp, additional_crushes=self.additional_crushes,
                    total_reward=self.guard_reward + self.damage_hp / HP_SCALE)
