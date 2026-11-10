"""Audit source-bound observations, actions, and contacts from weather captures."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

from event_bc import package
from soku_rl.policy.god.command_intents import SourceCommandCompiler
from soku_rl.rl.event_dataset import label_game
from soku_rl.rl.event_feature_store import observations
from soku_rl.rl.settlement_labels import check_file, read_json
from soku_rl.rl.settled_combos import CONTACT_KINDS, SettlementError, require
from soku_rl.rl.source_stream import atomic_json, source_rows
from soku_rl.rl.weather_settlement import CreatorEvidence, WeatherSettlementChains


def proven_creator_sites(folder):
    report = read_json(folder/'resolved-report.json')
    if report['status'] != 'PASS' or report['physics_input_contacts_parity'] != 'PASS':
        raise ValueError('Existing creator proof must have passed native parity')
    trace = folder/'resolved-events.jsonl.gz'
    check_file(trace, report['trace_sha256'])
    exe = Path(__file__).resolve().parents[2]/'th123_jp/th123.exe'
    with exe.open('rb') as stream:
        if hashlib.file_digest(stream, 'md5').hexdigest() != 'df35d1fbc7b583317adabe8cd9f53b2e':
            raise ValueError('Creator proof requires the verified TH123 1.10a executable')
    sites = set()
    with gzip.open(trace, 'rt', encoding='utf-8') as stream:
        for line in stream:
            for event in json.loads(line)['resolved_events']:
                if event.get('creator_static_verification') == 'PASS' and event['lineage'] == 'CREATOR_VERIFIED':
                    site = event['creator_callsite'], event['creator_helper_return']
                    if all(type(address) is int and address > 0 for address in site):
                        sites.add(site)
    if not sites:
        raise ValueError('No proven creator callsites')
    return sites


def audit(folder, compiler, creator_sites=()):
    game = read_json(folder / 'pool-game.json')['game']
    features = read_json(folder / 'bc-features.json')
    check_file(folder / 'source/stream.json', game['stream_sha256'])
    check_file(folder / 'decisions.json', game['decision_index_sha256'])
    index = read_json(folder / 'decisions.json')
    shard = folder / features['shard']
    check_file(shard, features['sha256'])
    rows = list(source_rows(folder / 'source'))
    records = [row['record'] for row in rows]
    frames = game['frames']
    if (len(records) != frames or features['frames'] != frames or
            features['game_id'] != game['game_id'] or features['source_sha256'] != game['stream_sha256'] or
            sum(len(obs) for _, _, obs in observations(shard, frames)) != 2 * frames):
        raise ValueError('Source and observation coverage mismatch')
    source = dict(game_id=game['game_id'], records=records, index=index)
    labels = label_game(source, compiler)
    roots = {(d['segment'], d['seat'], d['attack_instance']): d['decision_id']
             for d in index['decisions'] if d['category'] == 'attack'}
    mobility_phases = {(d['segment'], d['seat'], p['frame'], p['action_id']): d['decision_id']
                       for d in index['decisions'] if d['category'] == 'continuous_mobility'
                       for p in d['phases']}
    mobility_roots = {}
    for record in records:
        for event in record['events']:
            if event['kind'] != 'ACTION_TRANSITION' or not event.get('accepted'):
                continue
            instance = event.get('independent_action_instance')
            phase = (event['segment'], event['attacker_seat'], event['frame'], event['action_after'])
            if instance is not None and phase in mobility_phases:
                mobility_roots[(*phase[:2], instance)] = (
                    mobility_phases[phase], event['source_instance'], event['source_address'])
    contacts = defaultdict(Counter)
    mobility_contacts = defaultdict(Counter)
    errors = []
    initial = read_json(folder/'source/stream.json')['initial']
    previous_hp = [int(player['hp']) for player in initial['projection']['players']]
    expected = [hp - final for hp, final in zip(previous_hp, game['terminal']['hp'], strict=True)]
    damage_by_defender = [0, 0]
    noncontact_hp = []
    builder = WeatherSettlementChains()
    creator = CreatorEvidence(creator_sites, roots)
    for row in rows:
        record = row['record']
        hp_cursor = previous_hp.copy()
        frame = record['frame'] + 1
        def record_gap(seat, after, before_contact_order=None):
            before = hp_cursor[seat]
            if before != after:
                noncontact_hp.append(dict(frame=frame, seat=seat, hp_before=before,
                                          hp_after=after, hp_loss=before-after,
                                          before_contact_order=before_contact_order))
            hp_cursor[seat] = after
        for event in record['events']:
            event = creator.observe(event)
            if event['kind'] not in CONTACT_KINDS:
                continue
            try:
                builder.consume(event)
                defender = event['defender_seat']
                record_gap(defender, event['hp_before'], event['order'])
                hp_cursor[defender] = event['hp_after']
                token = event['segment'], event['attacker_seat'], event['attack_instance']
                require(token in roots or token in mobility_roots, 'CONTACT_ACCEPTED_ROOT_MISSING', event)
                require(event['lineage'] in ('DIRECT', 'CHILD', 'CREATOR_VERIFIED'),
                        'CONTACT_ROOT_NOT_PROVEN', event)
                if event['lineage'] == 'CREATOR_VERIFIED':
                    require(event.get('creator_static_verification') == 'PASS',
                            'CREATOR_STATIC_PROOF_MISSING', event)
                if token not in roots:
                    movement_id, actor_instance, actor_address = mobility_roots[token]
                    # Legacy parentless object events can inherit the owner's
                    # current generation even when a projectile spawned them.
                    require(event['lineage'] == 'CREATOR_VERIFIED' or
                            (event['source_instance'], event['source_address']) ==
                            (actor_instance, actor_address),
                            'MOBILITY_OBJECT_CREATOR_NOT_PROVEN', event)
                damage = event['hp_before'] - event['hp_after']
                damage_by_defender[event['defender_seat']] += damage
                outcome = event['hit_or_block'].lower()
                ledger = contacts[roots[token]] if token in roots else mobility_contacts[movement_id]
                ledger.update({outcome + '_events': 1, outcome + '_damage': damage})
            except SettlementError as error:
                errors.append(dict(code=error.code, event=error.event))
        previous_hp = [int(player['hp']) for player in row['reference']['projection']['players']]
        for seat, hp in enumerate(previous_hp):
            record_gap(seat, hp)
    if previous_hp != game['terminal']['hp']:
        raise ValueError('Terminal HP differs from the last source frame')
    noncontact_loss = [sum(e['hp_loss'] for e in noncontact_hp if e['seat'] == seat)
                       for seat in range(2)]
    accounted = [damage + gap for damage, gap in zip(damage_by_defender, noncontact_loss, strict=True)]
    settlement = builder.finish()
    labels['labels'] = [dict(label, native_contacts=dict(contacts.get(label['attack_root'], {})))
                        for label in labels['labels']]
    return dict(status='PASS' if not errors and accounted == expected else 'BLOCKED',
                game_id=game['game_id'], frames=frames, expected_damage=expected,
                attributed_damage=damage_by_defender, errors=errors, settlement=settlement,
                noncontact_hp=noncontact_hp, noncontact_net_loss=noncontact_loss,
                labels=labels, attack_contacts=dict(contacts), mobility_contacts=dict(mobility_contacts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--creator-proof', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    compiler = SourceCommandCompiler(package(args.config))
    sites = proven_creator_sites(args.creator_proof) if args.creator_proof else ()
    results = [audit(folder, compiler, sites) for folder in sorted(args.capture.glob('game-*'))
               if (folder / 'pool-game.json').is_file()]
    if not results:
        raise ValueError('No completed source captures')
    atomic_json(args.output, dict(games=results))
    for result in results:
        print(result['game_id'], result['status'], result['settlement']['counts'],
              result['attributed_damage'], '/', result['expected_damage'],
              Counter(error['code'] for error in result['errors']))
    if any(result['status'] != 'PASS' for result in results):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
