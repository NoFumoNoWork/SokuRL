import copy
import gzip
import json

import pytest

from soku_rl.rl.settlement_labels import (PARENT_SCHEMA, LEDGER_SCHEMA, SCHEMA,
    load_corrected_shard, payload, repair_shard, sha256, training_group)


def artifacts():
    roots, links, labels = [], {}, []
    for i in range(1, 6):
        roles = ['STARTER'] if i in (1, 3) else ['FOLLOWUP'] if i == 2 else []
        memberships = []
        if roles:
            ordinal = 2 if i == 2 else 1
            memberships = [dict(chain_id=[1, 2 if i < 3 else 4, 2, 0],
                event=[1, i+1, 2, 0], hit_ordinal=ordinal,
                role='FIRST_HIT' if ordinal == 1 else 'CONTINUATION',
                distinct_attack_ordinal=ordinal)]
        root = 'r' + str(i)
        roots.append(dict(root=root, token=[1, 0, i], native_action=300+i,
            frame=i+1, hit_memberships=memberships, damage_combo_roles=roles,
            hit_events=int(bool(roles)), block_events=int(i == 4),
            hp_damage=100 if roles else 0, chip_damage=10 if i == 4 else 0))
        continued = i in (3, 5)
        links[root] = dict(role='FOLLOWUP' if continued else 'OPENING',
            seat=0, segment=1, native_frame=i+1, action_after=300+i,
            stage=2 if continued else 1, chain_id='r'+str(i-1) if continued else root,
            parent_root='r'+str(i-1) if continued else None)
        choices = [26, 27] if i == 2 else [5]
        labels.append(dict(frame=i-1, seat=0, group='attack', attack_root=root,
            native_activation_frame=i+1, acceptable_actions=choices,
            acceptable_commands=['hold2B_24', 'hold2B_48'] if i == 2 else ['5A'],
            action=None if i == 2 else 5, command=None if i == 2 else '5A',
            target_kind='EQUIVALENCE_SET' if i == 2 else 'EXACT',
            strict_attack_role=dict(neutral_opener=dict(status='UNKNOWN'))))
    labels.append(dict(frame=5, seat=0, group='movement', attack_root=None,
                       acceptable_actions=[49], acceptable_commands=['6move']))
    parent = dict(schema=PARENT_SCHEMA, game_id='g', frames=8, labels=labels,
                  execution_annotations=dict(roots=links, chains=[]), _verified_file_sha256='bound')
    ledger = dict(schema=LEDGER_SCHEMA, status='PASS', game_id='g', frames=8,
                  source=dict(labels_sha256='bound'), attacks=roots, chains=[], blocks=[], counts={})
    return parent, ledger


def write(path, value):
    raw = json.dumps(value).encode()
    path.write_bytes(gzip.compress(raw) if path.suffix == '.gz' else raw)


def corrected_files(tmp_path):
    parent, ledger = artifacts()
    parent.pop('_verified_file_sha256')
    p = tmp_path / 'parent.json.gz'
    write(p, parent)
    parent['_verified_file_sha256'] = sha256(p)
    ledger['source']['labels_sha256'] = sha256(p)
    native = tmp_path / 'native.json.gz'
    write(native, ledger)
    fixed = repair_shard(parent, ledger)
    path = tmp_path / 'fixed.json.gz'
    write(path, fixed)
    entry = dict(labels=path.name, labels_sha256=sha256(path), parent_labels=str(p),
                 parent_labels_sha256=sha256(p), native_settlement=str(native), native_settlement_sha256=sha256(native))
    return entry, fixed


def test_native_combo_not_execution_range_and_all_targets_preserved():
    parent, ledger = artifacts()
    fixed = repair_shard(parent, ledger)
    assert fixed['schema'] == SCHEMA
    assert [l['training_group'] for l in fixed['labels']] == [
        'attack_combo_starter', 'attack_combo_followup', 'attack_combo_starter',
        'attack_block_contact', 'attack_no_contact', 'movement']
    assert len(fixed['attacks']) == 5
    for original, new in zip(parent['labels'], fixed['labels']):
        actual = {k:v for k,v in new.items() if k not in ('attack_context', 'training_group')}
        assert actual == payload(original)
    assert fixed['labels'][1]['acceptable_actions'] == [26, 27]
    assert 'UNKNOWN' not in json.dumps(fixed)
    assert fixed['attacks']['r2']['execution']['kind'] == 'HEAD'
    assert fixed['attacks']['r3']['execution']['kind'] == 'CONTINUATION'


@pytest.mark.parametrize('kind', ['identity', 'root', 'counter', 'link', 'seat', 'target'])
def test_conflicts_raise_instead_of_labelling_or_masking(kind):
    parent, ledger = artifacts()
    if kind == 'identity':ledger['source']['labels_sha256'] = 'other'
    if kind == 'root':ledger['attacks'].pop()
    if kind == 'counter':ledger['attacks'][1]['hit_memberships'][0]['hit_ordinal'] = 0
    if kind == 'link':parent['execution_annotations']['roots']['r3']['parent_root'] = None
    if kind == 'seat':parent['labels'][0]['seat'] = 1
    if kind == 'target':parent['labels'][0]['acceptable_actions'] = []
    with pytest.raises(ValueError):repair_shard(parent, ledger)


def test_consumer_rederives_annotations_even_if_mutated_shard_hash_is_updated(tmp_path):
    entry, fixed = corrected_files(tmp_path)
    assert load_corrected_shard(tmp_path, entry) == fixed
    forged = copy.deepcopy(fixed)
    forged['labels'][1]['training_group'] = 'attack_combo_starter'
    path = tmp_path / entry['labels']
    write(path, forged)
    entry['labels_sha256'] = sha256(path)
    with pytest.raises(ValueError, match='differs from native-derived'):
        load_corrected_shard(tmp_path, entry)


def test_invalid_native_role_never_gets_a_default():
    with pytest.raises(ValueError, match='Invalid native Combo roles'):
        training_group(dict(damage_combo_roles=['UNKNOWN']))
