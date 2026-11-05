"""Strict dataset annotation from existing native settlement facts only.

SokuLib CharacterManager.hpp: Combo.nbHits; th123_ai document.txt:453-456
warns that the displayed count persists. Platform exposes the count at the
damage calculation and after the resolver; neither time gaps nor action IDs
are a substitute for these fields. No native reader is implemented here.
"""
SCHEMA = 'native_settlement_chains_v1'
CONTACT_KINDS = {'HIT_RESOLUTION', 'BLOCK_HIGH_RESOLUTION', 'BLOCK_LOW_RESOLUTION'}


class SettlementError(ValueError):
    def __init__(self, code, event):
        self.code = code
        self.event = dict(event)
        super().__init__(code)


def require(condition, code, event):
    if not condition: raise SettlementError(code, event)


def event_key(event):
    return tuple(event[k] for k in ('segment', 'frame', 'order', 'attacker_seat'))


class SettlementChains:
    """Incremental annotator; missing evidence is an error, never a label.

    Chain IDs name the original first-hit event, not an engine-owned ID.
    Blocks are preserved as neutral contact facts, never supervised failures.
    """
    def __init__(self):
        self.chains = []
        self.blocks = []
        self.active = {}
        self.previous = None
        self.keys = set()

    def consume(self, event):
        if event['kind'] not in CONTACT_KINDS: return
        for name in ('segment', 'frame', 'order', 'attacker_seat', 'defender_seat',
                     'hp_before', 'hp_after', 'combo_count_before', 'combo_count_after', 'attack_instance'):
            require(name in event and type(event[name]) is int, 'MISSING_OR_INVALID_' + name.upper(), event)
        seat = event['attacker_seat']
        require(seat in (0, 1) and event['defender_seat'] == 1-seat, 'CONTACT_SEAT_CONFLICT', event)
        require(event['attack_instance'] > 0, 'MISSING_ATTACK_INSTANCE', event)
        key = event_key(event)
        require(key not in self.keys, 'DUPLICATE_CONTACT', event)
        require(self.previous is None or key[:3] > self.previous[:3], 'CONTACT_ORDER_CONFLICT', event)
        self.previous = key; self.keys.add(key)
        require(event['hp_before'] >= event['hp_after'], 'CONTACT_HP_INCREASE', event)
        damage = event['hp_before'] - event['hp_after']
        state_key = event['segment'], seat
        require('hit_or_block' in event, 'MISSING_CONTACT_OUTCOME', event)
        outcome = event['hit_or_block']
        if outcome == 'BLOCK':
            require(event['kind'] in ('BLOCK_HIGH_RESOLUTION', 'BLOCK_LOW_RESOLUTION'), 'BLOCK_KIND_CONFLICT', event)
            self.blocks.append(dict(event=list(key), attack_instance=event['attack_instance'],
                                    outcome='BLOCK', chip_damage=damage))
            return
        require(outcome == 'HIT' and event['kind'] == 'HIT_RESOLUTION', 'UNSUPPORTED_CONTACT_OUTCOME', event)
        require(type(event.get('rate_read_count')) is int and event['rate_read_count'] > 0,
                'DAMAGE_POINT_NOT_OBSERVED', event)
        before = event.get('combo_count_at_damage')
        after = event['combo_count_after']
        require(type(before) is int and 0 <= before < 65535, 'MISSING_DAMAGE_POINT_COUNT', event)
        require(after == before+1, 'NATIVE_HIT_COUNT_NOT_INCREMENTED_ONCE', event)
        if before == 0:
            chain = dict(chain_id=list(key), segment=state_key[0], attacker_seat=seat,
                         hits=[], attack_instances=[], hp_damage=0)
            self.chains.append(chain); self.active[state_key] = chain
        else:
            require(state_key in self.active, 'MISSING_NATIVE_CHAIN_PREFIX', event)
            chain = self.active[state_key]
            require(len(chain['hits']) == before, 'NATIVE_CHAIN_COUNTER_DISCONTINUITY', event)
        root = event['attack_instance']
        if root not in chain['attack_instances']: chain['attack_instances'].append(root)
        ordinal = chain['attack_instances'].index(root)+1
        chain['hits'].append(dict(event=list(key), hit_ordinal=after, attack_instance=root,
            distinct_attack_ordinal=ordinal, hp_damage=damage,
            hit_role='FIRST_HIT' if after == 1 else 'CONTINUATION'))
        chain['hp_damage'] += damage

    def finish(self):
        chains = self.chains
        return dict(schema=SCHEMA, chains=chains, blocks=self.blocks,
            counts=dict(chains=len(chains), hit_events=sum(len(c['hits']) for c in chains),
                        block_events=len(self.blocks), hp_damage=sum(c['hp_damage'] for c in chains),
                        chip_damage=sum(c['chip_damage'] for c in self.blocks)),
            semantics='Native settlement counts define hit chains; blocks are separate neutral facts. No time or cancellation rule.')


def compare_partitions(new, old_contacts):
    """Comparison is descriptive and cannot approve/reject the native contract."""
    new_groups = {frozenset(tuple(h['event']) for h in c['hits']) for c in new['chains']}
    old_groups = {}
    for contact in old_contacts:
        e = contact['event']
        if e['hit_or_block'] != 'HIT' or not contact['damage']: continue
        key = e['segment'], e['attacker_seat'], e['native_combo_id']
        old_groups.setdefault(key, set()).add(event_key(e))
    old_sets = {frozenset(v) for v in old_groups.values()}
    return dict(equal_partitions=len(new_groups & old_sets), only_new_partitions=len(new_groups-old_sets),
                only_old_partitions=len(old_sets-new_groups), acceptance_uses_difference=False)
