"""Read-only counts of native-confirmed learner 623B outcomes."""


class Native623Audit:
    """Track action 520 entered through command 514, not policy button calls.

    A blocked 623B is an unsafe failure under the current matchup criterion;
    contact with guard is not a success. An attempt remains observable for
    120 native frames. Shorter terminal windows are censored.
    """

    WINDOW = 120

    def __init__(self, learner_seat):
        self.learner_seat = learner_seat
        self.rounds = []
        self.current = None
        self.pending = []
        self.previous_action = None
        self.last_block_frame = None

    def observe(self, raw, events, step):
        frame = int(raw.frameId)
        if 'round_started' in step.events:
            self.current = dict(attempts=[])
            self.pending = []
            self.previous_action = None
            self.last_block_frame = None
        if self.current is None:
            return
        learner = raw.p1 if self.learner_seat == 0 else raw.p2
        action = int(learner.actionId)
        for event in events or ():
            if event.get('attacker_seat') != self.learner_seat:
                continue
            if (event.get('kind') == 'ACTION_TRANSITION'
                    and event.get('action_after') == 520
                    and event.get('command_combination_before') == 514
                    and event.get('accepted')):
                gap = (None if self.last_block_frame is None else
                       frame-self.last_block_frame)
                attempt = dict(frame=frame, prior_block_gap=gap,
                               pressure_context=gap is not None and 0 <= gap <= self.WINDOW,
                               source_block=False, source_hit=False,
                               empty_at_action_end=False)
                self.current['attempts'].append(attempt)
                self.pending.append(attempt)
            if event.get('defender_seat') != 1-self.learner_seat:
                continue
            outcome = event.get('hit_or_block')
            if outcome not in ('BLOCK', 'HIT'):
                continue
            if self.pending and event.get('source_action') == 520:
                attempt = self.pending[-1]
                if frame-attempt['frame'] <= self.WINDOW:
                    attempt['source_block' if outcome == 'BLOCK' else 'source_hit'] = True
            if outcome == 'BLOCK':
                self.last_block_frame = frame
        if self.previous_action == 520 and action != 520:
            for attempt in reversed(self.pending):
                if not attempt.get('span_finished'):
                    attempt['span_finished'] = True
                    attempt['empty_at_action_end'] = not (attempt['source_block']
                                                           or attempt['source_hit'])
                    break
        self.previous_action = action
        self.pending = [attempt for attempt in self.pending
                        if frame-attempt['frame'] < self.WINDOW]
        if 'round_finished' in step.events:
            for attempt in self.current['attempts']:
                attempt['window_complete'] = frame-attempt['frame'] >= self.WINDOW
                attempt.pop('span_finished', None)
            self.rounds.append(self.current)
            self.current = None
            self.pending = []

    def summary(self):
        attempts = [attempt for row in self.rounds for attempt in row['attempts']]
        complete = [attempt for attempt in attempts if attempt['window_complete']]
        return dict(rounds=self.rounds, accepted_623b=len(attempts),
                    empty_at_action_end=sum(a['empty_at_action_end'] for a in attempts),
                    complete_120f=len(complete),
                    bad_623b_120f=sum(not a['source_hit'] for a in complete),
                    no_source_contact_120f=sum(not a['source_block'] and not a['source_hit']
                                               for a in complete),
                    source_block_only_120f=sum(a['source_block'] and not a['source_hit']
                                               for a in complete),
                    source_hit_120f=sum(a['source_hit'] for a in complete),
                    pressure_attempts_120f=sum(a['pressure_context'] for a in complete))
