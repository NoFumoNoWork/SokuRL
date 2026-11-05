"""Offline indexing of existing native events, not Lua strategy inference."""
from collections import Counter, deque

from soku_rl.rl.state_pool import digest

SCHEMA = 'god_actual_execution_v1'
OFFSETS = (0, -3, -6, -9)
# Existing community motion names: third_party/th123_ai/source/motion.txt.
MOBILITY = {200, 201, 202, 203, 208, 209, 210, 211, 212, 214}
MOBILITY_PHASES = MOBILITY | {204, 215}


class ActualExecution:
    def __init__(self, game_id, split, initial):
        self.game_id, self.split = game_id, split
        self.frame = 0
        self.history = deque([initial], maxlen=10)
        self.decisions, self.starts, self.contacts = [], [], []
        self.roots, self.combos = {}, {}
        self.active = [None, None]
        self.pending_attack = [None, None]
        self.transitions = []
        self.seen = set()

    def node(self, seat, category, event, references):
        identity = digest([self.game_id, event['segment'], seat, event['order'], event['frame']])[:24]
        item = dict(decision_id=identity, game_id=self.game_id, split=self.split,
                    seat=seat, category=category, frame=self.frame,
                    native_frame=event['frame'], action_id=event['action_after'],
                    attack_instance=event.get('attack_instance'),
                    segment=event['segment'], evidence='NATIVE_ACTION_TRANSITION',
                    native_event=event, missing_offsets=[],
                    timing='pre-state S[f-1] -> native activation in f; NOT strategy choice',
                    command_mapping='SEE_COMPLETE_SOURCE_INPUT_AND_LUA_TRACE_NOT_UNIQUE_INVERSE',
                    outcome=dict(hits=0, blocks=0, damage=0, received_hit=False,
                                 interval_complete=False, interruption='UNKNOWN',
                                 definition='RECEIVED_HIT_UNTIL_NEXT_OWN_ATTACK_OR_KO_NOT_CAUSAL'))
        for offset in OFFSETS:
            start = self.frame + offset
            if start not in references:
                item['missing_offsets'].append(offset)
                continue
            self.starts.append(dict(node_id=digest([identity, start])[:24],
                decision_id=identity, game_id=self.game_id, split=self.split,
                seat=seat, category=category, frame=start, decision_frame=self.frame,
                event_offset=offset, reference_digest=references[start]['digest'],
                full_restore='INITIAL_SEED_AND_EXECUTED_PREFIX_REQUIRED',
                legality='ACTUAL_ACTIVATION_NOT_ALTERNATIVE_ACTION_LEGALITY',
                lstm_initialization='zero'))
        self.decisions.append(item)
        return item

    def close_attack(self, seat, reason, complete=True):
        item = self.pending_attack[seat]
        if item is not None:
            item['outcome'].update(end_input_frame_exclusive=self.frame,
                                   end_reason=reason, interval_complete=complete)
            if not complete and not item['outcome']['received_hit']:
                item['outcome']['received_hit'] = None
        self.pending_attack[seat] = None

    def close_mobility(self, seat, reason, complete=True):
        item = self.active[seat]
        if item is not None:
            item.update(end_input_frame_exclusive=self.frame, end_reason=reason,
                        interval_complete=complete)
            item['outcome'].update(interval_complete=complete,
                definition='CONTACTS_NOT_ASSIGNED_TO_MOBILITY; SEE_NATIVE_CONTACT_TIMELINE')
            item['outcome']['received_hit'] = None
        self.active[seat] = None

    def append(self, record, following):
        if record['frame'] != self.frame or following['frame'] != self.frame + 1:
            raise ValueError('Consecutive actual-execution source required')
        references = {r['frame']: r for r in self.history}
        for event in record['events']:
            if event['kind'] == 'ACTION_TRANSITION':
                seat = event['attacker_seat']
                key = (event['segment'], event['frame'], event['order'])
                if key in self.seen:
                    raise ValueError('Duplicate native transition')
                self.seen.add(key)
                if event['frame'] != self.frame + 1:
                    raise ValueError('Native transition/pre-state mismatch')
                action = event['action_after']
                self.transitions.append(event)
                if action not in MOBILITY_PHASES:
                    self.close_mobility(seat, 'NATIVE_EXIT_FROM_MOBILITY')
                if 300 <= action < 600 and event.get('accepted') and event.get('independent_action_instance') is not None:
                    root = (event['segment'], seat, event['attack_instance'])
                    if root in self.roots:
                        raise ValueError('Duplicate actual attack instance')
                    self.close_attack(seat, 'NEXT_OWN_ACTUAL_ATTACK')
                    item = self.node(seat, 'attack', event, references)
                    item['evidence'] = event['attack_start_evidence']
                    self.roots[root] = item
                    self.pending_attack[seat] = item
                elif action in MOBILITY and action != event['action_before']:
                    if self.active[seat] is None:
                        item = self.node(seat, 'continuous_mobility', event, references)
                        item.update(phases=[], direction_changes=[])
                        self.active[seat] = item
                    self.active[seat]['phases'].append(dict(frame=event['frame'], action_id=action))
            elif event.get('hit_or_block') in ('HIT', 'BLOCK'):
                seat = event['attacker_seat']
                root = (self.roots.get((event['segment'], seat, event.get('attack_instance')))
                        if event.get('lineage') in ('DIRECT','CHILD','CREATOR_VERIFIED') else None)
                damage = max(0, event['hp_before'] - event['hp_after'])
                hit = event['hit_or_block'] == 'HIT'
                contact = dict(event=event, activation_id=root['decision_id'] if root else None,
                               attribution='CONFIRMED_ATTACK_ROOT' if root else 'UNKNOWN_ROOT',
                               damage=damage)
                self.contacts.append(contact)
                if root is not None:
                    root['outcome']['hits' if hit else 'blocks'] += 1
                    root['outcome']['damage'] += damage
                if hit and damage:
                    defender = event['defender_seat']
                    pending = self.pending_attack[defender]
                    if pending:
                        pending['outcome']['received_hit'] = True
                    serial = event.get('native_combo_id')
                    if serial is not None:
                        self.combos.setdefault((event['segment'], seat, serial), []).append(contact)
        for seat in (0, 1):
            active = self.active[seat]
            if active is not None:
                signature = list(record['consumed'][seat])
                previous = active['direction_changes']
                if not previous or previous[-1]['consumed_inputs'] != signature:
                    previous.append(dict(input_frame=self.frame, consumed_inputs=signature,
                                         meaning='EXECUTED_INPUT_CHANGE_NOT_NEW_MOBILITY_ACTIVATION'))
        self.history.append(following)
        self.frame += 1

    def finish(self, complete=True):
        for seat in (0, 1):
            self.close_attack(seat, 'NATIVE_KO' if complete else 'CAPTURE_INCOMPLETE', complete)
            self.close_mobility(seat, 'NATIVE_KO' if complete else 'CAPTURE_INCOMPLETE', complete)
        combos = []
        for (segment, seat, serial), contacts in self.combos.items():
            roots = list(dict.fromkeys(c['activation_id'] for c in contacts if c['activation_id']))
            combos.append(dict(segment=segment, seat=seat, native_combo_id=serial,
                hits=len(contacts), attack_activation_ids=roots,
                distinct_known_attacks=len(roots), unknown_root_hits=sum(c['activation_id'] is None for c in contacts),
                first_frame=contacts[0]['event']['frame'], last_frame=contacts[-1]['event']['frame'],
                damage=sum(c['damage'] for c in contacts),
                evidence='NATIVE_COMBO_ID_AND_DAMAGE_EVENTS_NOT_HIT_COUNT_AS_ACTION_COUNT'))
        return dict(schema=SCHEMA, game_id=self.game_id, frames=self.frame,
            decisions=self.decisions, starts=self.starts, contacts=self.contacts,
            combos=combos, transitions=self.transitions,
            selection='ALL_ACTUAL_ATTACK_STARTS_AND_CONTINUOUS_MOBILITY_NO_CAP',
            counts=dict(decisions=len(self.decisions), starts=len(self.starts),
                decisions_by_category=dict(Counter(d['category'] for d in self.decisions)),
                starts_by_category=dict(Counter(s['category'] for s in self.starts)),
                multi_hit_combos=sum(c['hits'] > 1 for c in combos),
                unresolved_contact_roots=sum(c['activation_id'] is None for c in self.contacts)),
            caveats=['Activation is not hit or successful strategy; attempts remain in source inputs.',
                'Pressure links without native Combo evidence are chronological, not proven cancel chains.',
                'Consecutive native mobility phases share a segment until native exit; turns are internal.',
                'Received-hit interval is not proof the attack was interrupted; unknown is retained.',
                'No defense labels. Delayed projectiles retain attack-root association where available.'])
