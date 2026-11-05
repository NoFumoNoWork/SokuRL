"""Native settlement facts -> causal command labels, with separate axes.

Only existing frozen artifacts are read. No gameplay, process reading, model,
time-gap grouping, default command, or outcome-dependent supervision mask.
"""
from collections import Counter
import copy
import gzip
import hashlib
import json
from pathlib import Path

from soku_rl.rl.settled_combos import SCHEMA as LEDGER_SCHEMA

SCHEMA = 'native_settlement_supervision_v1'
PARENT_SCHEMA = 'verified_charge_duration_equivalence_v1'
OBSOLETE_LABEL_FIELDS = {'strict_attack_role', 'strict_non_attack', 'execution_role'}


def read_json(path):
    path = Path(path)
    if path.suffix == '.gz':
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_file(path, expected):
    require(sha256(path) == expected, 'Artifact hash mismatch: ' + str(path))


def training_group(fact):
    roles = fact['damage_combo_roles']
    require(roles in ([], ['STARTER'], ['FOLLOWUP'], ['FOLLOWUP', 'STARTER']),
            'Invalid native Combo roles')
    if roles == ['STARTER']:
        return 'attack_combo_starter'
    if roles == ['FOLLOWUP']:
        return 'attack_combo_followup'
    if roles:
        return 'attack_combo_starter_and_followup'
    require(fact['hit_events'] == 0, 'Hit event without Combo membership')
    return 'attack_block_contact' if fact['block_events'] else 'attack_no_contact'


def payload(label):
    """The only replaced fields are explicitly obsolete role annotations."""
    return {k:v for k,v in label.items() if k not in OBSOLETE_LABEL_FIELDS}


def repair_shard(parent, ledger):
    require(parent['schema'] == PARENT_SCHEMA and ledger['schema'] == LEDGER_SCHEMA,
            'Explicit charge-equivalence parent and native settlement ledger required')
    require(ledger['status'] == 'PASS', 'Native settlement ledger did not pass')
    require(parent['game_id'] == ledger['game_id'] and parent['frames'] == ledger['frames'],
            'Parent and native ledger identity differ')
    source = ledger['source']
    require(source['labels_sha256'] == parent['_verified_file_sha256'], 'Ledger was built from another parent shard')
    roots = {r['root']: r for r in ledger['attacks']}
    links = parent['execution_annotations']['roots']
    require(len(roots) == len(ledger['attacks']) and set(roots) == set(links),
            'Accepted attack instances were lost or duplicated')
    facts = {}
    for root, original in roots.items():
        fact = copy.deepcopy(original)
        link = links[root]
        require(link['role'] in ('OPENING', 'FOLLOWUP'), 'Invalid execution-link kind')
        require((link['seat'], link['segment'], link['native_frame'], link['action_after']) ==
                (fact['token'][1], fact['token'][0], fact['frame'], fact['native_action']),
                'Native root and execution link disagree: ' + root)
        memberships = fact['hit_memberships']
        require(len(memberships) == fact['hit_events'], 'Incomplete native hit membership')
        roles = sorted({'STARTER' if m['distinct_attack_ordinal'] == 1 else 'FOLLOWUP' for m in memberships})
        require(roles == fact['damage_combo_roles'], 'Root roles differ from settlement membership')
        for membership in memberships:
            require(membership['hit_ordinal'] >= 1 and membership['distinct_attack_ordinal'] >= 1,
                    'Invalid hit or attack ordinal')
            require(membership['role'] == ('FIRST_HIT' if membership['hit_ordinal'] == 1 else 'CONTINUATION'),
                    'Invalid native hit role')
        is_head = link['role'] == 'OPENING'
        require((link['parent_root'] is None) == is_head and (link['stage'] == 1) == is_head,
                'Execution chain has inconsistent head/parent/stage')
        fact['execution'] = dict(chain_id=link['chain_id'], parent_root=link['parent_root'],
                                 stage=link['stage'], kind='HEAD' if is_head else 'CONTINUATION')
        fact['training_group'] = training_group(fact)
        facts[root] = fact
    for fact in facts.values():
        link = fact['execution']
        if link['parent_root'] is not None:
            require(link['parent_root'] in facts, 'Missing execution parent')
            earlier = facts[link['parent_root']]
            require(earlier['execution']['chain_id'] == link['chain_id'] and
                    earlier['execution']['stage']+1 == link['stage'] and
                    earlier['token'][:2] == fact['token'][:2], 'Execution parent identity conflict')
    labels, counts, seen = [], Counter(), set()
    for original in parent['labels']:
        label = copy.deepcopy(payload(original))
        key = label['seat'], label['frame']
        require(key not in seen, 'Multiple labels at one decision')
        seen.add(key)
        require(bool(label['acceptable_actions']) and bool(label['acceptable_commands']), 'Missing action target')
        if label['group'] == 'attack':
            root = label['attack_root']
            require(root in facts, 'Supervised attack missing native root')
            fact = facts[root]
            require(label['seat'] == fact['token'][1] and label['native_activation_frame'] == fact['frame'],
                    'Supervision seat/native activation mismatch')
            label['attack_context'] = fact
            label['training_group'] = fact['training_group']
        else:
            require(label['group'] == 'movement' and label['attack_root'] is None, 'Invalid non-attack label')
            label['training_group'] = 'movement'
        labels.append(label)
        counts[label['training_group']] += 1
        counts['labels'] += 1
        counts['equivalent_targets'] += len(label['acceptable_actions']) > 1
    require(len(labels) == len(parent['labels']), 'Label coverage changed')
    return dict(schema=SCHEMA, game_id=parent['game_id'], frames=parent['frames'], labels=labels,
                attacks=facts, hit_chains=ledger['chains'], blocks=ledger['blocks'],
                execution_chains=parent['execution_annotations']['chains'], counts=dict(counts),
                native_counts=ledger['counts'],
                semantics=dict(combo='Original settlement hit counts, independent of cancellation and time gaps',
                               execution='Captured action succession, NOT damaging Combo or neutral opening',
                               block='Preserved command supervision, not a negative label',
                               no_contact='Preserved command supervision, not an invented neutral opening',
                               actor_input='No retrospective metadata added to observation',
                               targets='All original exact/equivalent command targets and onsets unchanged'))


def load_corrected_shard(folder, entry):
    """Re-derive annotations at consumer admission, not just trust a PASS flag."""
    folder = Path(folder)
    path = folder / entry['labels']
    check_file(path, entry['labels_sha256'])
    parent_path = Path(entry['parent_labels'])
    check_file(parent_path, entry['parent_labels_sha256'])
    ledger_path = Path(entry['native_settlement'])
    check_file(ledger_path, entry['native_settlement_sha256'])
    parent = read_json(parent_path)
    parent['_verified_file_sha256'] = entry['parent_labels_sha256']
    expected = repair_shard(parent, read_json(ledger_path))
    actual = read_json(path)
    require(actual == expected, 'Corrected supervision differs from native-derived annotations')
    return actual
