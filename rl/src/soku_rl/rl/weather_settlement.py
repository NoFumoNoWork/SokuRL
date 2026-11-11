"""Settlement extensions for weather pilots, using recorded native events."""
from soku_rl.rl.settled_combos import CONTACT_KINDS, SettlementChains, event_key, require


class CreatorEvidence:
    """Promote an existing V10 candidate only with a proven callsite and creator."""

    def __init__(self, sites, roots):
        self.sites = sites
        self.roots = roots
        self.objects = {}

    def observe(self, event):
        source_event = event['kind'] in ('OBJECT_CREATED', 'OBJECT_ACTIVATED')
        if not source_event and event['kind'] not in CONTACT_KINDS:
            return event
        scope = event['segment'], event['attacker_seat']
        identity = (*scope, event.get('source_instance'), event['source_address'])
        root = (*scope, event.get('attack_instance'))
        if event['lineage'] == 'CREATOR_CANDIDATE':
            site = event.get('creator_callsite'), event.get('creator_helper_return')
            creator = (*scope, event.get('creator_instance'), event.get('creator_address'))
            if site in self.sites and self.objects.get(creator) == root and root in self.roots:
                if event['kind'] == 'OBJECT_CREATED' or self.objects.get(identity) == root:
                    event = dict(event, lineage='CREATOR_VERIFIED', creator_static_verification='PASS')
        if (source_event and root in self.roots and
                event.get('source_instance') and event['lineage'] in ('DIRECT', 'CHILD', 'CREATOR_VERIFIED')):
            self.objects[identity] = root
        return event


class WeatherSettlementChains(SettlementChains):
    def __init__(self):
        super().__init__()
        self.armor = []

    def consume(self, event):
        if event['kind'] not in CONTACT_KINDS or event.get('hit_or_block') != 'ARMOR':
            return super().consume(event)
        for name in ('segment', 'frame', 'order', 'attacker_seat', 'defender_seat',
                     'hp_before', 'hp_after', 'attack_instance',
                     'combo_count_before', 'combo_count_after'):
            require(type(event.get(name)) is int, 'MISSING_OR_INVALID_' + name.upper(), event)
        seat = event['attacker_seat']
        require(seat in (0, 1) and event['defender_seat'] == 1-seat, 'CONTACT_SEAT_CONFLICT', event)
        require(event['kind'] == 'HIT_RESOLUTION', 'ARMOR_KIND_CONFLICT', event)
        require(event['attack_instance'] > 0, 'MISSING_ATTACK_INSTANCE', event)
        require(event['hp_before'] >= event['hp_after'], 'CONTACT_HP_INCREASE', event)
        key = event_key(event)
        require(key not in self.keys, 'DUPLICATE_CONTACT', event)
        require(self.previous is None or key[:3] > self.previous[:3], 'CONTACT_ORDER_CONFLICT', event)
        self.keys.add(key)
        self.previous = key
        self.armor.append(dict(
            event=list(key), outcome='ARMOR', attack_instance=event['attack_instance'],
            hp_damage=event['hp_before'] - event['hp_after'],
            combo_count_before=event['combo_count_before'], combo_count_after=event['combo_count_after']))

    def finish(self):
        result = super().finish()
        result.update(schema='weather_settlement_chains_v1', armor=self.armor)
        result['counts'].update(armor_events=len(self.armor),
                                armor_damage=sum(contact['hp_damage'] for contact in self.armor))
        result['semantics'] += ' Armor is a separate damage contact with the recorded native counter retained.'
        return result
