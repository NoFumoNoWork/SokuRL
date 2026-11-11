"""Confirmed card activations from existing public native observations/events.

Marisa-only contract for the fixed BO3 course. No memory reads, input labels or
hand-loss-only inference. Skill cards can directly execute a normal skill:
teacher-card-demo frame1595/seat0/card103 and frame3425/seat1/card101 prove this.
Match selected card removal with its skill-level increase for that path.

SokuLib/src/Action.hpp: 690 skill; 691..698 system; 600..619 spell200..219;
650..669 are alternate effects, NOT automatically new activations. Accepted
DIRECT native input-scope transitions are activation evidence, not F attempts.
Snapshot-only evidence additionally requires selected-card removal. These are
confirmed activation LOWER BOUNDS, not proof of all consumptions or effects.
Spell/system rules have synthetic tests; only skills have a native demo fixture.
"""
from collections import Counter

KINDS = ('system', 'skill', 'battle_spell')
METRIC = 'confirmed_activation_lower_bound_v1'
SPELL_DAMAGE_METRIC = 'native_spell_root_damage_lower_bound_v1'


def _player(row):
    values = (row['char'], row['act'], *row['cards'], *row['skills'])
    if (len(row['cards']) != 10 or len(row['skills']) != 16
            or any(type(x) is not int for x in values)):
        raise ValueError('Existing char/act/cards10/skills16 integer observation required')
    return dict(char=row['char'], act=row['act'], cards=tuple(row['cards'][::2]),
                skills=tuple(row['skills']))


def _kind(card):
    if 0 <= card < 100:
        return 'system'
    if 100 <= card < 116:
        return 'skill'
    if 200 <= card < 220:
        return 'battle_spell'
    return None


def _matches(action, card, *, removed):
    kind = _kind(card)
    if kind == 'skill':
        return action == 690
    if kind == 'system':
        return 691 <= action <= 698
    if kind == 'battle_spell':
        return action == card+400 or (removed and action == card+450)
    return False


class CardUseAccounting:
    """One instance per match: observe(frame, native.players, events, complete=...).

    Observe frame0 then every native frame, including between rounds. Do not
    reset on a new round. `events` may be None for observation-only replay;
    `complete` declares continuous observations and (if supplied) no lost events.
    Missing frames/data make that match's public totals null, never fake zeros.
    summary fields are ready to copy into the runner's completed-match row.
    Teacher means opposite seat; passive is an opponent, not a demonstrator.
    """
    def __init__(self, student_seat, segment):
        if type(student_seat) is not int or student_seat not in (0, 1):
            raise ValueError('Explicit student seat required')
        if type(segment) is not int or segment <= 0:
            raise ValueError('Positive native match segment required')
        self.student_seat, self.segment = student_seat, segment
        self.frame = None
        self.previous = None
        self.available = [True, True]
        self.counts = [dict.fromkeys(KINDS, 0), dict.fromkeys(KINDS, 0)]
        self.records = []
        self.seen_scopes = set()
        self.pending_card = [None, None]
        self.spell_casts = [[], []]
        self.spell_roots = {}

    def observe(self, frame, players, events=None, *, complete):
        if type(frame) is not int or frame < 0 or type(complete) is not bool:
            raise ValueError('Nonnegative native frame and explicit completeness required')
        if self.frame is not None and frame <= self.frame:
            raise ValueError('Exactly one chronological observation per frame required')
        if len(players) != 2:
            raise ValueError('Two native player observations required')
        current = tuple(_player(row) for row in players)
        events = list(events or [])
        for event in events:
            if event.get('frame') != frame or event.get('segment') != self.segment:
                raise ValueError('Card evidence frame/segment mismatch')
        continuous = complete and (frame == 0 if self.frame is None else frame == self.frame+1)
        if not continuous:
            self.available = [False, False]
        for seat, now in enumerate(current):
            if now['char'] != 1:
                self.available[seat] = False
            if self.previous is None or not continuous or now['char'] != 1:
                continue
            old = self.previous[seat]
            card = old['cards'][0]  # Bridge publishes hand in selected-card order.
            kind = _kind(card)
            if kind is None:
                continue
            removed = Counter(old['cards'])[card] > Counter(now['cards'])[card]
            evidence = None
            new_event = False
            scopes = []
            roots = set()
            for event in events:
                if (event.get('kind') != 'ACTION_TRANSITION' or event.get('attacker_seat') != seat
                        or event.get('accepted') is not True or event.get('lineage') != 'DIRECT'):
                    continue
                scope, instance = event.get('native_input_scope'), event.get('attack_instance')
                if type(scope) is not int or scope <= 0 or type(instance) is not int or instance <= 0:
                    continue
                action = event.get('action_after')
                if type(action) is int and _matches(action, card, removed=removed):
                    key = (seat, scope)
                    scopes.append(key)
                    if key not in self.seen_scopes:
                        evidence = 'accepted_native_card_activation'
                        new_event = True
                        roots.add(instance)
            if removed and kind == 'skill' and now['skills'][card-100] > old['skills'][card-100]:
                evidence = 'selected_skill_removed_and_level_increased'
            elif (removed and now['act'] != old['act']
                    and _matches(now['act'], card, removed=True)):
                evidence = evidence or 'selected_card_removed_and_activation_entered'
            already_counted = self.pending_card[seat] == card and not new_event
            if evidence and not already_counted:
                # Multiple setters and skill-state confirmation within this frame
                # describe one activation, not multiple cards spent as spell cost.
                self.counts[seat][kind] += 1
                self.records.append(dict(frame=frame, seat=seat, card_id=card,
                                         kind=kind, evidence=evidence))
                if kind == 'battle_spell':
                    root = next(iter(roots)) if len(roots) == 1 else None
                    cast = dict(card_id=card, root=root, hit_damage=0, chip_damage=0)
                    self.spell_casts[seat].append(cast)
                    if root is not None:
                        key = (seat, root)
                        if key in self.spell_roots:
                            raise ValueError('Multiple spell activations share one native attack root')
                        self.spell_roots[key] = cast
            if removed and self.pending_card[seat] == card:
                self.pending_card[seat] = None
            if new_event and not removed:
                self.pending_card[seat] = card
            self.seen_scopes.update(scopes)
        if continuous and self.spell_roots:
            for event in events:
                kind = event['kind']
                if kind not in ('HIT_RESOLUTION', 'BLOCK_HIGH_RESOLUTION', 'BLOCK_LOW_RESOLUTION'):
                    continue
                seat = event['attacker_seat']
                cast = self.spell_roots.get((seat, event.get('attack_instance')))
                if cast is None or event.get('lineage') not in ('DIRECT', 'CHILD', 'CREATOR_VERIFIED'):
                    continue
                if seat not in (0, 1) or event.get('defender_seat') != 1-seat:
                    raise ValueError('Invalid spell contact owner')
                before, after = event.get('hp_before'), event.get('hp_after')
                if type(before) is not int or type(after) is not int or before < after:
                    raise ValueError('Invalid spell contact HP')
                cast['hit_damage' if kind == 'HIT_RESOLUTION' else 'chip_damage'] += before - after
        self.frame, self.previous = frame, current

    def summary(self):
        result = dict(card_use_metric=METRIC, card_use_evidence=list(self.records),
                      spell_damage_metric=SPELL_DAMAGE_METRIC)
        for name, seat in (('student', self.student_seat), ('teacher', 1-self.student_seat)):
            valid = self.available[seat] and self.frame is not None
            result[f'{name}_card_uses'] = sum(self.counts[seat].values()) if valid else None
            result[f'{name}_card_uses_by_kind'] = dict(self.counts[seat]) if valid else None
            per_card = {}
            for cast in self.spell_casts[seat]:
                values = per_card.setdefault(str(cast['card_id']), dict(casts=0, bound_casts=0,
                    damaging_casts=0, hit_damage=0, chip_damage=0))
                values['casts'] += 1
                values['bound_casts'] += cast['root'] is not None
                values['damaging_casts'] += cast['hit_damage'] + cast['chip_damage'] > 0
                for key in ('hit_damage', 'chip_damage'):
                    values[key] += cast[key]
            if valid:
                totals = {key: sum(row[key] for row in per_card.values()) for key in
                          ('casts', 'bound_casts', 'damaging_casts', 'hit_damage', 'chip_damage')}
                result[f'{name}_spell_damage'] = dict(totals, by_card=per_card)
            else:
                result[f'{name}_spell_damage'] = None
        return result
