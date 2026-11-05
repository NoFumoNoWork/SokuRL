"""Bind corrected event targets to immutable, independently verified features."""
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from soku_rl.policy.action63 import HAS_ATTACK, INDEX, character_mask
from soku_rl.rl.danger_contract import (ACTION63_CHARACTER_INDEX as CHARACTER_INDEX,
                                      ACTION63_CONTROL_INDEX as CONTROL_INDEX)
from soku_rl.rl.settlement_labels import (SCHEMA, PARENT_SCHEMA, LEDGER_SCHEMA,
    check_file, load_corrected_shard, read_json, sha256)


def observation_stream(path, frames):
    """Read each existing C-order NPY plane once, without unpacking all eight."""
    if frames < 4 or frames % 4:
        raise ValueError('Complete four-phase frame count required')
    with ZipFile(path) as archive, archive.open('observations.npy') as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError('Unsupported NPY observation format')
        if shape != (4, 2, frames//4, 1481) or fortran or dtype != np.dtype('<f4'):
            raise ValueError('Invalid chronological observation layout or dtype')
        for phase in range(4):
            for seat in (0, 1):
                obs = np.empty((frames//4, 1481), dtype=np.float32)
                view = memoryview(obs).cast('B')
                offset = 0
                while offset < len(view):
                    size = stream.readinto(view[offset:offset+65536])
                    if not size:
                        raise ValueError('Truncated observation plane')
                    offset += size
                yield phase, seat, obs
        if stream.read(1):
            raise ValueError('Trailing observation bytes')


def bind_features(features, report, dataset_path):
    features, dataset_path = Path(features), Path(dataset_path)
    dataset = read_json(dataset_path)
    native_roles = dataset.get('schema') == SCHEMA
    if dataset.get('schema') not in (SCHEMA, PARENT_SCHEMA):
        raise ValueError('Explicit native-settlement or legacy charge-equivalence dataset required')
    if native_roles:
        if dataset['status'] != 'PASS':
            raise ValueError('Corrected dataset not accepted')
        check_file(dataset['parent'], dataset['parent_sha256'])
        check_file(dataset['native_report'], dataset['native_report_sha256'])
        native_report = read_json(dataset['native_report'])
        if (native_report['schema'] != LEDGER_SCHEMA or native_report['status'] != 'PASS' or
                native_report['failed'] != 0 or native_report['dataset_sha256'] != dataset['parent_sha256']):
            raise ValueError('Native settlement acceptance identity conflict')
        parent_games = {g['game_id']:g for g in read_json(dataset['parent'])['games']}
        native_games = {g['game_id']:g for g in native_report['results']}
    old_path = Path(report['dataset']) / 'dataset.json'
    if sha256(old_path) != report['dataset_sha256']:
        raise ValueError('Original feature admission changed')
    old = {g['game_id']: g for g in read_json(old_path)['games']}
    latest = {g['game_id']: g for g in dataset['games']}
    episodes, counts = [], Counter()
    for case in report['cases']:
        entry = latest[case['game_id']]
        if native_roles:
            parent_entry = parent_games[entry['game_id']]
            native_entry = native_games[entry['game_id']]
            if (entry['parent_labels_sha256'] != parent_entry['labels_sha256'] or
                    Path(entry['parent_labels']).resolve() !=
                    (Path(dataset['parent']).parent / parent_entry['labels']).resolve() or
                    entry['native_settlement_sha256'] != native_entry['sha256'] or
                    Path(entry['native_settlement']).resolve() !=
                    (Path(dataset['native_report']).parent / native_entry['file']).resolve() or
                    entry['split'] != parent_entry['split'] or native_entry['status'] != 'PASS'):
                raise ValueError('Corrected shard provenance differs from parent/native manifests')
        if case['split'] == 'test' or entry['split'] != case['split']:
            raise ValueError('Whole-game split conflict or sealed test data')
        if entry['game']['source_sha256'] != old[case['game_id']]['game']['source_sha256']:
            raise ValueError('Feature and target source identities differ')
        path = features / case['shard']
        label_path = dataset_path.parent / entry['labels']
        if sha256(path) != case['sha256'] or sha256(label_path) != entry['labels_sha256']:
            raise ValueError('Feature or label shard changed')
        data = load_corrected_shard(dataset_path.parent, entry) if native_roles else read_json(label_path)
        labels = {}
        for label in data['labels']:
            key = label['seat'], label['frame']
            if key in labels:
                raise ValueError('Multiple labels at one decision; no implicit replacement')
            labels[key] = label
        if case.get('phases') != [0, 1, 2, 3]:
            raise ValueError('Verified chronological four-phase features required')
        for phase, seat, obs in observation_stream(path, case['frames']):
            if not np.isfinite(obs).all():
                raise ValueError('Incomplete or invalid feature timeline')
            if not np.all(obs[:, CHARACTER_INDEX] == 1):
                raise ValueError('Marisa mirror feature contract required')
            targets = np.zeros((len(obs), 63), bool)
            actions = np.full(len(obs), -1, np.int64)
            groups, contexts = [], []
            for i in range(len(obs)):
                label = labels.get((seat, phase + 4*i))
                contexts.append(label)
                if label is None:
                    groups.append('unsupervised'); continue
                choices = label['acceptable_actions']
                if (not choices or len(set(choices)) != len(choices) or
                    any(type(a) is not int or not 0 <= a < 63 or not character_mask(1)[a] for a in choices)):
                    raise ValueError('Invalid or character-incompatible action target')
                active = int(round(float(obs[i, CONTROL_INDEX])*63))-1
                if not -1 <= active < 63:
                    raise ValueError('Corrupt cached executor context')
                if active >= 0 and HAS_ATTACK[active] and choices != [INDEX['5move']]:
                    raise ValueError(f'FEATURE_EXECUTOR_CONTEXT_CONFLICT:{case["game_id"]}:{seat}:{phase+4*i}')
                targets[i, choices] = True
                if len(choices) == 1: actions[i] = choices[0]
                # Role annotations remain diagnostics, never Actor inputs.
                if native_roles:
                    group = label['training_group']
                elif label.get('attack_root') is not None:
                    role = data['execution_annotations']['roots'][label['attack_root']]['role']
                    if role not in ('OPENING', 'FOLLOWUP'):
                        raise ValueError('Invalid legacy execution role')
                    group = 'attack_execution_head' if role == 'OPENING' else 'attack_execution_followup'
                else:
                    group = 'movement'
                groups.append(group)
                counts[case['split'] + ':' + group] += 1
                counts['equivalent_targets'] += len(choices) > 1
            episodes.append(dict(game_id=case['game_id'], seat=seat, phase=phase,
                split=case['split'], obs=obs, actions=actions, valid=targets.any(1),
                acceptable_actions=targets, groups=groups, contexts=contexts))
        counts['games'] += 1
        counts['native_frames'] += case['frames']
    return episodes, dict(schema=dataset['schema'], dataset=str(dataset_path.resolve()),
        dataset_sha256=sha256(dataset_path), counts=dict(counts),
        source_games=len(dataset['games']), feature_games=len(report['cases']),
        limitation='Only verified cached feature intervals; not full720 feature coverage',
        chronology='all four phases and both seats retained; no time compression',
        role_axis='NATIVE_DAMAGE_COMBO' if native_roles else 'LEGACY_EXECUTION_ONLY_NOT_COMBO')
