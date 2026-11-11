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


def _review_frozen_pair(path):
    report = json.loads(path.read_text(encoding='utf-8'))
    if (report.get('schema') != 'bo3_lfo_frozen_pairs_v1' or report.get('status') != 'PASS'
            or not report.get('native_closed') or not report.get('source_unchanged')
            or report.get('ppo_updates') != 0 or report.get('lfo_updates') != 0):
        raise ValueError('Completed frozen BO3 comparison required')
    arms = report['arms']
    if (set(arms) != {'baseline', 'lfo'} or arms['baseline']['lanes'] != arms['lfo']['lanes']
            or any(len(arm['games']) != 2 for arm in arms.values())):
        raise ValueError('Two complete paired outcomes required')
    return dict(path=str(path.resolve()), sha256=sha(path))


def prepare(runs, heldout_seed, output, *, replay=(), frozen_evaluation=None):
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
    verified_spells = [target for path in replay for target in replay_targets(path, sources, heldout_seed)]
    event_keys = {(item['seed'], item['seat'], item['frame']) for item in verified_spells}
    if len(event_keys) != len(verified_spells):
        raise ValueError('Distinct verified battle spell decisions required')
    formal_evidence = None
    if frozen_evaluation:
        if len({item['seed'] for item in verified_spells}) < 2 or len({item['card_id'] for item in verified_spells}) < 2:
            raise ValueError('Formal dataset requires distinct replay-verified spell and seed evidence')
        formal_evidence = _review_frozen_pair(frozen_evaluation)

    inferred_by_seed = {seed: candidates(trial) for seed, trial in by_seed.items()}
    selection_keys = None
    if formal_evidence:
        # There are many repeated hand rotations and few verified uses. Keep a
        # bounded amount of E supervision, focused on selecting the two spells.
        selection_keys = set()
        for spell in verified_spells:
            eligible = [(seed, item['seat'], item['frame'])
                        for seed, inferred in inferred_by_seed.items() for item in inferred
                        if item['action'] == 63 and item['frame'] % 4 == 0
                        and item['card_id'] == spell['card_id']]
            if not eligible:
                raise ValueError(f"No observed selection of verified spell {spell['card_id']}")
            positions = np.linspace(0, len(eligible)-1, min(len(eligible), 2), dtype=int)
            selection_keys.update(eligible[i] for i in positions)

    observations, starts, rows, actions, kinds = [], [], [], [], []
    offset = 0
    for seed, trial in by_seed.items():
        found = inferred_by_seed[seed]
        for seat in (0, 1):
            labels = [item for item in found if item['seat'] == seat and item['frame'] % 4 == 0]
            if verified_spells:
                labels = [item for item in labels if item['action'] == 63]
                if selection_keys is not None:
                    labels = [item for item in labels if (seed, seat, item['frame']) in selection_keys]
                elif len(labels) > 4:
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
    manifest = dict(schema=SCHEMA, accepted_for=('formal' if formal_evidence else
                    'pilot' if verified_spells else 'diagnostic'),
                    teacher_actions_used_for_labels=False,
                    data_file=data.name, data_sha256=sha(data), collection_reports=sources,
                    train_seeds=list(by_seed), heldout_seed=heldout_seed,
                    heldout_input_audit=audit, targets=kinds,
                    battle_replays=[dict(path=str(path.resolve()), sha256=sha(path)) for path in replay],
                    frozen_evaluation=formal_evidence,
                    mask='Marisa catalog. Switch effect at t+1; battle spell input timing established by replay.')
    path = output / 'manifest.json'
    path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return path, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, nargs='+', required=True)
    parser.add_argument('--holdout-seed', type=int, required=True)
    parser.add_argument('--replay', type=Path, nargs='+', default=(),
                        help='Successful native 4F replay reports for training spells.')
    parser.add_argument('--frozen-evaluation', type=Path, help='Complete paired BO3 report required for formal mode.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    path, manifest = prepare(args.run, args.holdout_seed, args.output, replay=args.replay,
                             frozen_evaluation=args.frozen_evaluation)
    print(json.dumps(dict(manifest=str(path), sha256=sha(path), targets=len(manifest['targets']),
                          audit=manifest['heldout_input_audit'])))


if __name__ == '__main__':
    main()
