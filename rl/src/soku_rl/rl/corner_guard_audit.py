"""Diagnostic evidence for a corner guard KO, using existing native frames/events."""


class CornerGuardAudit:
    def __init__(self, opponent_seat):
        self.opponent_seat = opponent_seat
        self.rounds = []
        self.current = None

    def observe(self, raw, events, step, settled_rounds):
        frame = int(raw.frameId)
        if 'round_started' in step.events:
            self.current = dict(start_frame=frame, frames=0, native_input_samples=0,
                                released_input_frames=[], wrong_direction_frames=[],
                                block_frames=[], crush_frames=[], hit_frames=[],
                                precrush_hp_events=[], min_spirit=1000,
                                min_max_spirit=1000, last_hp=500,
                                initial_native=[], guard_streak=0,
                                guard_ready_frame=None, first_contact_frame=None,
                                first_hp_one_frame=None, hp_one_guard_streak=0,
                                hp_one_guard_max_streak=0)
        row = self.current
        if row is None:
            return
        own = raw.p1 if self.opponent_seat == 0 else raw.p2
        other = raw.p2 if self.opponent_seat == 0 else raw.p1
        row['frames'] += 1
        back_held = ((int(own.input.horizontalAxis) > 0)
                     - (int(own.input.horizontalAxis) < 0)) == -int(own.facing)
        if int(own.hp) == 1:
            if row['first_hp_one_frame'] is None:
                row['first_hp_one_frame'] = frame
            row['hp_one_guard_streak'] = row['hp_one_guard_streak']+1 if back_held else 0
            row['hp_one_guard_max_streak'] = max(
                row['hp_one_guard_max_streak'], row['hp_one_guard_streak'])
        elif row['first_hp_one_frame'] is not None:
            row['hp_one_guard_streak'] = 0
        if (frame >= row['start_frame']+62 and row['first_contact_frame'] is None
                and int(own.hp) == 500 and back_held
                and int(own.actionId) in (1, 2)):
            row['guard_streak'] += 1
            if row['guard_streak'] >= 60 and row['guard_ready_frame'] is None:
                row['guard_ready_frame'] = frame
                row['guard_ready_distance'] = abs(float(own.x)-float(other.x))
        elif row['first_contact_frame'] is None:
            row['guard_streak'] = 0
        recent = row.setdefault('recent_frames', [])
        recent.append(dict(frame=frame, hp=int(own.hp), spirit=int(own.spirit),
                           max_spirit=int(own.maxSpirit), action=int(own.actionId),
                           facing=int(own.facing), horizontal=int(own.input.horizontalAxis),
                           vertical=int(own.input.verticalAxis),
                           opponent_action=int(other.actionId),
                           contacts=[dict(kind=event.get('kind'),
                                          outcome=event.get('hit_or_block'),
                                          hp_before=event.get('hp_before'),
                                          hp_after=event.get('hp_after'))
                                     for event in events or ()
                                     if event.get('defender_seat') == self.opponent_seat
                                     and event.get('hit_or_block') in ('HIT', 'BLOCK')]))
        if len(recent) > 48:
            del recent[0]
        if frame-row['start_frame'] in (0, 1, 2, 3, 60, 61, 62, 120):
            row['initial_native'].append(dict(frame=frame, hp=int(own.hp),
                                              x=float(own.x), facing=int(own.facing),
                                              action=int(own.actionId),
                                               back_counter=int(own.input.horizontalAxis),
                                               opponent_x=float(other.x),
                                               distance=abs(float(own.x)-float(other.x))))
        row['min_spirit'] = min(row['min_spirit'], int(own.spirit))
        row['min_max_spirit'] = min(row['min_max_spirit'], int(own.maxSpirit))
        if frame > row['start_frame'] and 'round_finished' not in step.events:
            expected = -int(own.facing)
            actual = int(own.input.horizontalAxis)
            if ((actual > 0) - (actual < 0)) != expected:
                row['wrong_direction_frames'].append(frame)
            if (int(own.input.horizontalAxis) == 0 and int(own.input.verticalAxis) == 0
                    and not any(int(getattr(own.input, key)) for key in
                                ('a', 'b', 'c', 'd', 'changeCard', 'spellcard'))):
                row['released_input_frames'].append(frame)
        for event in events or ():
            if event.get('attacker_seat') == self.opponent_seat and event.get('kind') == 'NATIVE_INPUT_SAMPLE':
                row['native_input_samples'] += 1
                values = event['native_inputs_before']
                axis = int(values[0])
                if (frame > row['start_frame'] and
                        ((axis > 0) - (axis < 0)) != -int(own.facing)):
                    row.setdefault('native_sample_wrong_direction', []).append(frame)
            if event.get('defender_seat') != self.opponent_seat:
                continue
            kind = event.get('kind')
            if (row['first_contact_frame'] is None
                    and event.get('hit_or_block') in ('HIT', 'BLOCK')):
                row['first_contact_frame'] = frame
            if kind in ('BLOCK_HIGH_RESOLUTION', 'BLOCK_LOW_RESOLUTION') and event.get('hit_or_block') == 'BLOCK':
                row['block_frames'].append(frame)
            elif kind == 'HIT_RESOLUTION' and event.get('hit_or_block') == 'HIT':
                row['hit_frames'].append(frame)
        if (int(own.actionId) in (143, 145) and
                (not row['crush_frames'] or row['crush_frames'][-1] != frame)):
            row['crush_frames'].append(frame)
        if int(own.hp) < row['last_hp'] and not row['crush_frames']:
            contacts = [event.get('hit_or_block') for event in events or ()
                        if event.get('defender_seat') == self.opponent_seat]
            classification = ('HIT' if 'HIT' in contacts else
                              'BLOCK_CHIP' if 'BLOCK' in contacts else 'UNKNOWN')
            row['precrush_hp_events'].append(dict(frame=frame,
                                                  hp_before=row['last_hp'],
                                                  hp_after=int(own.hp),
                                                  classification=classification))
        row['last_hp'] = int(own.hp)
        if 'round_finished' in step.events:
            settled = settled_rounds[-1]
            row['reason'] = settled['reason']
            row['winner'] = settled['winner']
            row['end_frame'] = frame
            row['guard_ready_before_contact'] = bool(
                row['guard_ready_frame'] is not None
                and (row['first_contact_frame'] is None
                     or row['guard_ready_frame'] < row['first_contact_frame']))
            row['guard_break_confirmed'] = bool(
                row['crush_frames'] and row['min_max_spirit'] <= 800 and
                any(block <= row['crush_frames'][0] for block in row['block_frames']))
            row['break_before_hit'] = bool(
                row['guard_break_confirmed'] and row['hit_frames']
                and min(row['crush_frames']) <= min(row['hit_frames'])
                and all(event['classification'] == 'BLOCK_CHIP'
                        for event in row['precrush_hp_events']))
            row['corner_guard_ko'] = bool(
                row['reason'] == 'ko' and row['winner'] != self.opponent_seat
                and row['break_before_hit'] and not row['released_input_frames']
                and not row['wrong_direction_frames']
                and not row.get('native_sample_wrong_direction'))
            self.rounds.append(row)
            self.current = None

    def summary(self):
        return dict(rounds=self.rounds,
                    ko_rounds=sum(row['reason'] == 'ko' and row['winner'] != self.opponent_seat
                                  for row in self.rounds),
                    confirmed_corner_guard_ko=sum(row['corner_guard_ko'] for row in self.rounds))
