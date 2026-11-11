"""Build a PPO pilot dataset from native, observation-only card examples."""

import argparse
import json
from pathlib import Path

import numpy as np

from soku_rl.policy.action65 import character_mask
from soku_rl.rl.bo3_lfo_dataset import SCHEMA
from soku_rl.rl.bo3_lfo_inverse import audit_card_events, infer_card_events
from train_bo3_cards import sha


def json_rows(path):
    with path.open(encoding='utf-8') as stream:
        yield from map(json.loads, stream)


def checked_file(trial, filename, category):
    path = Path(trial['folder']) / filename
    if sha(path) != trial[category][filename]:
        raise ValueError(f'Native collection hash mismatch: {path}')
    return path


def candidates(trial):
    return infer_card_events(json_rows(checked_file(trial, 'observations.jsonl', 'sidecar_files')))


def replay_targets(path, sources, heldout_seed):
    if path is None:
        return []
    report = json.loads(path.read_text(encoding='utf-8'))
    known = {item['sha256'] for item in sources}
    if (report['status'] != 'PASS' or not report['native_closed']
            or report['collection_report_sha256'] not in known or report['seed'] == heldout_seed):
        raise ValueError('Replay must validate a training seed and close its native games')
    window = json.loads((path.parent / 'window.json').read_text(encoding='utf-8'))
    original = {r['frame']: r['players'] for r in window['original']}
    cast = report['original_activation']
    result = []
    for pulse in report['executable_grid_pulses']:
        observed = {r['frame']: r['players'] for r in window[f'pulse_{pulse}']}
        if observed[pulse] != original[pulse]:
            continue
        result.append(dict(frame=pulse, seat=cast['seat'], action=64, card_id=cast['card_id'],
                           kind='battle_spell', verified_by='native_4f_replay', seed=report['seed']))
    if not result:
        raise ValueError('No executable 4F battle spell on a matching pre-input state')
    # Two successful pulses for one observed cast are alternative timings.
    # Use the earliest tested decision, once, rather than duplicating the cast.
    return [min(result, key=lambda item: item['frame'])]


def prepare(runs, heldout_seed, output, *, replay=None):
    by_seed = {}
    sources = []
    for run in runs:
        report_path = run / 'report.json'
        report = json.loads(report_path.read_text(encoding='utf-8'))
        if (report.get('schema') != 'bo3_lfo_collection_v1' or report.get('mode') != 'teacher'
                or report.get('status') != 'COLLECTED_NOT_CALIBRATED' or not report.get('native_closed')):
            raise ValueError('Completed native teacher collection required')
        sources.append(dict(path=str(run.resolve()), sha256=sha(report_path)))
        for trial in report['trials']:
            seed = trial['seed']
            if trial['status'] != 'COLLECTED' or seed in by_seed:
                raise ValueError('Independent, completed native teacher seeds required')
            by_seed[seed] = trial
    if heldout_seed not in by_seed or len(by_seed) < 2:
        raise ValueError('Independent, completed native teacher seeds required')
    holdout = by_seed.pop(heldout_seed)
    audited = candidates(holdout)
    audit = audit_card_events(audited, json_rows(checked_file(holdout, 'audit-inputs.jsonl', 'sidecar_files')))
    if any(not counts['on_grid_matches'] or counts['on_grid_matches'] != counts['on_grid_candidates']
           for counts in audit.values()):
        raise ValueError(f'Held-out E/F timing calibration did not pass: {audit}')
    verified_spells = replay_targets(replay, sources, heldout_seed)

    observations, starts, rows, actions, kinds = [], [], [], [], []
    offset = 0
    for seed, trial in by_seed.items():
        found = candidates(trial)
        for seat in (0, 1):
            labels = [item for item in found if item['seat'] == seat and item['frame'] % 4 == 0]
            if verified_spells:
                labels = [item for item in labels if item['action'] == 63]
                if len(labels) > 4:
                    # Keep samples across the prefix without overcounting repeated rotations.
                    labels = [labels[i] for i in np.linspace(0, len(labels)-1, 4, dtype=int)]
                labels += [item for item in verified_spells if item['seed'] == seed and item['seat'] == seat]
            if not labels:
                continue
            path = checked_file(trial, f'teacher-seat{seat}.npz', 'observation_files')
            with np.load(path, allow_pickle=False) as trace:
                if (set(trace.files) != {'schema', 'observations', 'frames', 'episode_starts'}
                        or trace['schema'].item() != 'factual1547_v1'):
                    raise ValueError('Teacher data must contain only causal observations and alignment')
                frames = trace['frames']
                if not np.array_equal(frames, np.arange(len(frames))*4):
                    raise ValueError('Teacher observations must preserve the full four-frame decision grid')
                observations.append(trace['observations'])
                starts.append(trace['episode_starts'])
            for item in labels:
                index = item['frame'] // 4
                if index >= len(frames):
                    raise ValueError('No causal policy prefix at the inferred card command')
                rows.append(offset+index)
                actions.append(item['action'])
                kinds.append({**item, 'seed': seed})
            offset += len(frames)
    if not 2 <= len(actions) <= 256 or set(actions) != {63, 64}:
        raise ValueError('Native teacher demonstrations must include both executable E and F candidates')

    output.mkdir(parents=True)
    data = output / 'targets.npz'
    np.savez_compressed(data, observations=np.concatenate(observations), episode_starts=np.concatenate(starts),
                        rows=np.asarray(rows, np.int64), actions=np.asarray(actions, np.int64),
                        legal_masks=np.tile(character_mask(1), (len(rows), 1)))
    manifest = dict(schema=SCHEMA, accepted_for='pilot' if verified_spells else 'diagnostic',
                    teacher_actions_used_for_labels=False,
                    data_file=data.name, data_sha256=sha(data), collection_reports=sources,
                    train_seeds=list(by_seed), heldout_seed=heldout_seed,
                    heldout_input_audit=audit, targets=kinds,
                    battle_replay=(dict(path=str(replay.resolve()), sha256=sha(replay),
                                        targets=verified_spells) if verified_spells else None),
                    mask='Marisa catalog. Native effect observed at t+1; no executor busy state in teacher input.')
    path = output / 'manifest.json'
    path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return path, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, nargs='+', required=True)
    parser.add_argument('--holdout-seed', type=int, required=True)
    parser.add_argument('--replay', type=Path, help='Successful native 4F replay report for a training spell.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    path, manifest = prepare(args.run, args.holdout_seed, args.output, replay=args.replay)
    print(json.dumps(dict(manifest=str(path), sha256=sha(path), targets=len(manifest['targets']),
                          audit=manifest['heldout_input_audit'])))


if __name__ == '__main__':
    main()
