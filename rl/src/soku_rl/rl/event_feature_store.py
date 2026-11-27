"""Lossless, bounded four-phase storage for complete native teacher games.

This is a storage version, not a new policy observation. All actual frames,
including a final incomplete 4F interval, retain their true phase and seat.
"""
from pathlib import Path
import mmap
import os
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from soku_rl.policy.action63 import HAS_ATTACK, INDEX, character_mask
from soku_rl.rl.danger_contract import ACTION63_CHARACTER_INDEX, ACTION63_CONTROL_INDEX
from soku_rl.rl.settlement_labels import SCHEMA as LABEL_SCHEMA, check_file, load_corrected_shard, read_json
from soku_rl.rl.settlement_labels import sha256
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.storage_paths import storage_root

SCHEMA = 'native_event_features_ragged_v1'
WIDTH = 1481
CONTROL = 'NO_STUDENT_EXECUTOR_IN_RECORDED_TEACHER_GAME'
SOURCE_STORAGE_ROOTS = tuple(storage_root() / name for name in ('datasets', 'run-data', 'runs'))


def source_metadata(root, entry):
    """Use original capture/replay bindings without loading a whole game in RAM."""
    root = Path(root).resolve()
    game = entry['game']
    source = (root / game['source_manifest']).resolve()
    artifact = (root / game['artifact_root']).resolve()
    allowed = (root, *(p.resolve() for p in SOURCE_STORAGE_ROOTS))
    if not all(any(path.is_relative_to(base) for base in allowed) for path in (source,artifact)):
        raise ValueError('Source outside project and configured data storage')
    check_file(source, game['source_sha256'])
    check_file(artifact / game.get('index_file', 'decisions.json.gz'), game['index_sha256'])
    binding, report = read_json(artifact / 'binding.json'), read_json(artifact / 'report.json')
    if binding['replay'] != report or any(report[k] != game[k] for k in (
            'game_id', 'frames', 'source_sha256', 'index_sha256')):
        raise ValueError('Original replay binding mismatch')
    origin, manifest = binding['source_game'], read_json(source)
    if (game['status'] != 'PASS' or manifest['status'] != 'PASS_NATIVE_KO' or
            manifest['frames'] != game['frames'] or origin['frames'] != game['frames'] or
            origin['game_id'] != entry['game_id'] or
            any(p['char'] != 1 for p in manifest['initial']['projection']['players'])):
        raise ValueError('Complete original Marisa mirror game required')
    return dict(source=source, artifact=artifact, world_seed=origin['world_seed'], manifest=manifest)


def reuse_verified_cases(output, folders, dataset_folder, entries):
    """Retain complete prior per-game proofs; never admit an interrupted prefix.

    A blocked batch can contain fully accepted independent games. Their receipts,
    hashes and original per-frame acceptance must all agree before reuse.
    """
    output, dataset_folder = Path(output).resolve(), Path(dataset_folder).resolve()
    selected = {entry['game_id']: entry for entry in entries}
    imported = []
    for folder in map(lambda p:Path(p).resolve(), folders):
        if not folder.is_relative_to(output.parents[0]) and not folder.is_relative_to(dataset_folder.parents[0]):
            raise ValueError('Reuse source must stay inside project run storage')
        report_path = folder/'report.json'
        report = read_json(report_path)
        if (report['schema'] != SCHEMA or not report.get('private_dll_restored') or
                report['dataset_sha256'] != sha256(dataset_folder/'dataset.json') or
                report['status'] not in ('PASS_NATIVE_FEATURE_EXPORT', 'BLOCKED')):
            raise ValueError('Prior export identity/restoration not verified')
        prior = {case['game_id']:case for case in report['cases']}
        if len(prior) != len(report['cases']):
            raise ValueError('Duplicated accepted receipt in source report')
        for game_id, case in prior.items():
            if game_id not in selected or (output/(game_id+'.case.json')).exists():
                continue
            receipt = folder/(game_id+'.case.json')
            if (read_json(receipt) != case or case['native_parity'] not in (
                    'PASS_EVERY_FRAME_INCLUDING_KO', 'LIVE_PRE_INPUT_NATIVE_KO') or
                    case['input_consumption'] != 'PASS_EVERY_FRAME_BOTH_SEATS'):
                raise ValueError('Missing strict full-game acceptance receipt')
            for _ in game_episodes(folder,case,dataset_folder,selected[game_id]):
                pass
            source = folder/case['shard']
            target = output/(game_id+'.npz')
            if target.exists():
                raise ValueError('Never overwrite an unaccepted feature artifact')
            os.link(source,target)
            check_file(target,case['sha256'])
            copied = dict(case,shard=target.name,reused_from=dict(
                receipt=str(receipt),receipt_sha256=sha256(receipt),
                source=str(source),sha256=case['sha256'],
                report=str(report_path),report_sha256=sha256(report_path)))
            atomic_json(output/(game_id+'.case.json'),copied)
            imported.append(game_id)
    return imported


def phase_frames(frames, phase):
    if type(frames) is not int or frames < 1 or type(phase) is not int or not 0 <= phase < 4:
        raise ValueError('Positive native frame count and phase0..3 required')
    return len(range(phase, frames, 4))


class FeatureWriter:
    """Spool one game on disk, then losslessly compress eight chronological planes."""
    def __init__(self, folder, frames):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=False)
        self.frames, self.next_frame = frames, 0
        self.arrays = {}
        for phase in range(4):
            for seat in (0, 1):
                key = f'observations_{phase}_{seat}'
                count = phase_frames(frames, phase)
                if count:
                    self.arrays[phase, seat] = np.lib.format.open_memmap(
                        self.folder / (key + '.npy'), mode='w+', dtype='<f4', shape=(count, WIDTH))

    def append(self, frame, observations):
        if frame != self.next_frame or frame >= self.frames or len(observations) != 2:
            raise ValueError('Consecutive actual frames and both seats required')
        for seat, observation in enumerate(observations):
            value = np.asarray(observation)
            if value.shape != (WIDTH,) or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError('Actual finite float32 policy observation required')
            self.arrays[frame % 4, seat][frame // 4] = value
        self.next_frame += 1

    def close(self):
        for array in self.arrays.values():
            array.flush()
            array._mmap.close()
        self.arrays.clear()

    def finish(self, target):
        if self.next_frame != self.frames:
            raise ValueError('Incomplete native game; no accepted feature shard')
        self.close()
        target = Path(target)
        if target.exists():
            raise ValueError('Never overwrite a completed feature shard')
        pending = target.with_suffix('.pending.npz')
        with ZipFile(pending, 'x', compression=ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
            for phase in range(4):
                for seat in (0, 1):
                    key = f'observations_{phase}_{seat}.npy'
                    path = self.folder / key
                    if phase_frames(self.frames, phase):
                        archive.write(path, key)
                    else:
                        with archive.open(key, 'w', force_zip64=True) as stream:
                            np.lib.format.write_array(stream, np.empty((0, WIDTH), '<f4'), allow_pickle=False)
        pending.rename(target)
        # Delete only this writer's checked spool files, never a source directory.
        for path in self.folder.iterdir():
            if path.name not in {f'observations_{p}_{s}.npy' for p in range(4) for s in (0, 1)}:
                raise ValueError('Unexpected spool artifact; preserve it for inspection')
            path.unlink()
        self.folder.rmdir()


class LiveFeatureWriter:
    """Spool original observations until the native KO determines the length."""

    def __init__(self, spool):
        self.spool = Path(spool)
        self.stream = self.spool.open('xb')
        self.frames = 0

    def append(self, frame, values):
        array = np.asarray(values)
        if (frame != self.frames or array.shape != (2, WIDTH) or
                array.dtype != np.float32 or not np.isfinite(array).all()):
            raise ValueError('Consecutive finite observations for both seats required')
        self.stream.write(array.astype('<f4', copy=False).tobytes())
        self.frames += 1

    def close(self):
        self.stream.close()

    def finish(self, target, frames):
        self.close()
        if frames < 1 or frames != self.frames:
            raise ValueError('Live features do not cover the complete native game')
        target = Path(target)
        pending = target.with_suffix('.pending.npz')
        if target.exists():
            raise FileExistsError(target)
        with self.spool.open('rb') as source:
            with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as mapping:
                values = np.ndarray((frames, 2, WIDTH), dtype='<f4', buffer=mapping)
                with ZipFile(pending, 'x', compression=ZIP_DEFLATED, compresslevel=1) as archive:
                    for phase in range(4):
                        for seat in (0, 1):
                            with archive.open(f'observations_{phase}_{seat}.npy', 'w', force_zip64=True) as stream:
                                np.lib.format.write_array(stream, values[phase::4, seat], allow_pickle=False)
                del values
        pending.rename(target)
        self.spool.unlink()


def observations(path, frames):
    """Yield one bounded plane; no full-game or full-dataset NPZ materialization."""
    with ZipFile(path) as archive:
        expected = {f'observations_{p}_{s}.npy' for p in range(4) for s in (0, 1)}
        if set(archive.namelist()) != expected or len(archive.namelist()) != 8:
            raise ValueError('Eight unique chronological observation planes required')
        for phase in range(4):
            for seat in (0, 1):
                with archive.open(f'observations_{phase}_{seat}.npy') as stream:
                    version = np.lib.format.read_magic(stream)
                    if version == (1, 0):
                        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
                    elif version == (2, 0):
                        shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
                    else:
                        raise ValueError('Unsupported NPY version')
                    if shape != (phase_frames(frames, phase), WIDTH) or fortran or dtype != np.dtype('<f4'):
                        raise ValueError('Feature plane layout differs from true native frame coverage')
                    array = np.empty(shape, dtype=dtype)
                    view, offset = memoryview(array).cast('B') if array.size else memoryview(bytearray()), 0
                    while offset < len(view):
                        size = stream.readinto(view[offset:offset + 65536])
                        if not size:
                            raise ValueError('Truncated feature payload')
                        offset += size
                    if stream.read(1) or not np.isfinite(array).all():
                        raise ValueError('Trailing or non-finite observation payload')
                    yield phase, seat, array


def target_plane(obs, labels, phase, seat):
    targets = np.zeros((len(obs), 63), bool)
    actions = np.full(len(obs), -1, np.int64)
    groups, contexts = [], []
    for i in range(len(obs)):
        label = labels.get((seat, phase + 4 * i))
        contexts.append(label)
        if label is None:
            groups.append('unsupervised')
            continue
        choices = label['acceptable_actions']
        if not choices or len(set(choices)) != len(choices) or any(
                type(a) is not int or not 0 <= a < 63 or not character_mask(1)[a] for a in choices):
            raise ValueError('Invalid native-supervised action target')
        active = int(round(float(obs[i, ACTION63_CONTROL_INDEX]) * 63)) - 1
        if not -1 <= active < 63 or (active >= 0 and HAS_ATTACK[active] and choices != [INDEX['5move']]):
            raise ValueError('Executor context conflicts with command label')
        targets[i, choices] = True
        if len(choices) == 1:
            actions[i] = choices[0]
        groups.append(label['training_group'])
    return dict(obs=obs, actions=actions, valid=targets.any(1), acceptable_actions=targets,
                groups=groups, contexts=contexts, seat=seat, phase=phase)


def game_episodes(folder, case, dataset_folder, entry):
    """Validated same-game causal features and native target sets for the trainer."""
    if (case['game_id'] != entry['game_id'] or case['split'] != entry['split'] or
            case['frames'] != entry['game']['frames'] or case['source_sha256'] != entry['game']['source_sha256'] or
            case['labels_sha256'] != entry['labels_sha256'] or case['control_contract'] != CONTROL):
        raise ValueError('Feature/source/target identity mismatch')
    path = Path(folder) / case['shard']
    if not path.resolve().is_relative_to(Path(folder).resolve()):
        raise ValueError('Feature shard escapes dataset')
    check_file(path, case['sha256'])
    data = load_corrected_shard(dataset_folder, entry)
    labels = {(x['seat'], x['frame']): x for x in data['labels']}
    if len(labels) != len(data['labels']) or any(not 0 <= f < case['frames'] or s not in (0, 1) for s, f in labels):
        raise ValueError('Duplicate or out-of-game target')
    count = 0
    for phase, seat, obs in observations(path, case['frames']):
        if not np.all(obs[:, ACTION63_CHARACTER_INDEX] == 1):
            raise ValueError('Wrong learner character')
        if np.any(obs[:, ACTION63_CONTROL_INDEX:ACTION63_CONTROL_INDEX + 4]):
            raise ValueError('Teacher replay cannot claim an active student executor')
        episode = target_plane(obs, labels, phase, seat)
        count += int(episode['valid'].sum())
        yield dict(episode, game_id=case['game_id'], split=case['split'])
    if count != len(labels) or count != case['valid_labels']:
        raise ValueError('A true-frame target was omitted')


def iter_feature_episodes(folder, dataset_path, *, include_sealed_test=False):
    """Opt-in test access; default training iteration never exposes sealed games."""
    folder, dataset_path = Path(folder), Path(dataset_path)
    report, dataset = read_json(folder / 'report.json'), read_json(dataset_path)
    if (report['schema'] != SCHEMA or report['status'] != 'PASS_NATIVE_FEATURE_EXPORT' or
            dataset['schema'] != LABEL_SCHEMA or dataset['status'] != 'PASS'):
        raise ValueError('Complete native feature export required')
    check_file(dataset_path, report['dataset_sha256'])
    entries = {g['game_id']: g for g in dataset['games']}
    if len(report['cases']) != len(entries) or {c['game_id'] for c in report['cases']} != set(entries):
        raise ValueError('Full feature coverage required')
    for case in report['cases']:
        if case['split'] == 'test' and not include_sealed_test:
            continue
        yield from game_episodes(folder, case, dataset_path.parent, entries[case['game_id']])
