"""Export action evidence and 4F candidates from verified raw BO3 archives."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime
import gzip
from itertools import zip_longest
import json
from pathlib import Path

import numpy as np

from sokurl_platform.command_input import DIRECTIONS
from soku_rl.policy import action65
from soku_rl.rl.actual_execution import MOBILITY
from soku_rl.rl.card_hand_residual import HAND_START, confirmed_card_history
from soku_rl.rl.event_dataset import native_target_matches, sha256
from soku_rl.rl.settled_combos import CONTACT_KINDS, SettlementError
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.weather_settlement import WeatherSettlementChains


AXES = {axes: direction for direction, axes in DIRECTIONS.items()}


def direction_candidate(keys, facing, character):
    if facing not in (-1, 1) or any(keys[2:5]) or any(keys[6:]):
        return None
    x, y = keys[:2]
    axes = (((x > 0) - (x < 0)) * facing, (y > 0) - (y < 0))
    name = str(AXES[axes]) + ('D' if keys[5] else 'move')
    index = action65.INDEX.get(name)
    return index if index is not None and action65.character_mask(character)[index] else None


def export_match(entry, folder):
    source, end = Path(entry['folder']), entry['frames']
    source_hashes = entry['sidecar_files'] | entry['observation_files']
    for name, digest in source_hashes.items():
        if sha256(source/name) != digest:
            raise ValueError(f'Changed archive {source/name}')

    frames = np.arange(0, end + 1, 4, dtype=np.int32)
    movement = np.zeros((2, len(frames), 65), dtype=np.bool_)
    card_pressed = np.zeros((2, len(frames), 2), dtype=np.bool_)
    hands = np.empty((2, len(frames), 10), dtype=np.int16)
    labels, errors = [], []
    counts = Counter()
    prior_inputs = None
    prior_players = None
    settlement = WeatherSettlementChains()
    candidates = {}
    with ((source/'observations.jsonl').open(encoding='utf-8') as observations,
          (source/'audit-inputs.jsonl').open(encoding='utf-8') as inputs,
          gzip.open(source/'native-events.jsonl.gz', 'rt', encoding='utf-8') as event_stream):
        for frame, (obs_line, input_line, event_line) in enumerate(zip_longest(observations, inputs, event_stream)):
            if obs_line is None or event_line is None or bool(input_line) != (frame < end):
                raise ValueError(f'Incomplete archive at frame {frame}')
            obs, events = json.loads(obs_line), json.loads(event_line)
            if obs['frame'] != frame or events['frame'] != frame or events['segment'] != obs['segment']:
                raise ValueError(f'Observation and event alignment failed at {frame}')
            players = obs['players']
            for seat, player in enumerate(players):
                hand = player['cards']
                if frame % 4 == 0:
                    hands[seat, frame//4] = hand
                if prior_players is not None and prior_inputs[seat][6]:
                    before = prior_players[seat]['cards']
                    slots = sum(card >= 0 for card in before[::2])
                    if slots >= 2 and hand != before and hand == before[2:2*slots] + before[:2] + before[2*slots:]:
                        counts['confirmed_rotation'] += 1
                        labels.append(dict(kind='confirmed_rotation', seat=seat, frame=frame,
                                           anchor=(frame-1)//4*4, choices=[63]))
            for event in events['events']:
                kind = event['kind']
                if kind in CONTACT_KINDS:
                    counts[kind] += 1
                    if kind != 'HIT_RESOLUTION' and event['hit_or_block'] == 'BLOCK' and prior_inputs is not None:
                        seat = event['defender_seat']
                        player = prior_players[seat]
                        choice = direction_candidate(prior_inputs[seat], player['dir'], player['char'])
                        labels.append(dict(kind='defense_contact', seat=seat, frame=frame,
                                           anchor=(frame-1)//4*4, choices=[] if choice is None else [choice],
                                           event=event['order']))
                    try:
                        settlement.consume(event)
                    except SettlementError as error:
                        errors.append(dict(frame=frame, event=event['order'], code=error.code))
                    continue
                if kind != 'ACTION_TRANSITION':
                    continue
                seat, action = event['attacker_seat'], event['action_after']
                bound = event['accepted'] and event['lineage'] == 'DIRECT' and event['native_input_scope']
                choices = []
                if bound and frame:
                    character = players[seat]['char']
                    key = character, action
                    if key not in candidates:
                        allowed = action65.character_mask(character)
                        candidates[key] = [i for i in range(63) if allowed[i]
                                           and native_target_matches(i, {'action_id': action})]
                    choices = candidates[key]
                mobility = action in MOBILITY and action != event['action_before']
                if mobility and not choices and prior_inputs is not None:
                    actor = prior_players[seat]
                    choice = direction_candidate(prior_inputs[seat], actor['dir'], actor['char'])
                    choices = [] if choice is None else [choice]
                counts['transition'] += 1
                counts['bound_root'] += bool(bound)
                counts['transition_with_candidates'] += bool(choices)
                labels.append(dict(kind='transition', category='mobility' if mobility else 'transition',
                                   seat=seat, frame=frame, action_id=action,
                                   anchor=(frame-1)//4*4 if frame else None, choices=choices,
                                   root=event['attack_instance'], event=event['order'], direct=bool(bound)))

            if input_line is not None:
                row = json.loads(input_line)
                if (row['frame'] != frame or row['consumed_frame'] != frame+1
                        or row['segment'] != obs['segment'] or row['teacher_requested'] != row['keys']):
                    raise ValueError(f'Invalid teacher input at {frame}')
                prior_inputs = row['consumed']
                for seat, (keys, submitted) in enumerate(zip(prior_inputs, row['keys'], strict=True)):
                    card_pressed[seat, frame//4] |= np.logical_or(keys[6:8], submitted[6:8])
                    player = players[seat]
                    choice = direction_candidate(keys, player['dir'], player['char'])
                    if choice is not None:
                        movement[seat, frame//4, choice] = True
            prior_players = players

    if frame != end:
        raise ValueError('Terminal observation missing')
    targets = entry['native_card_targets']
    for target in targets:
        seat, frame = target['seat'], target['frame']
        labels.append(dict(kind='confirmed_cast', seat=seat, frame=frame, anchor=(frame-1)//4*4,
                           choices=[64], card_id=target['card_id']))
    history = np.stack([confirmed_card_history(targets, seat=seat, frames=frames) for seat in range(2)])
    for seat in range(2):
        with np.load(source/f'teacher-seat{seat}.npz', allow_pickle=False) as archive:
            if not np.array_equal(archive['frames'], frames) or not np.array_equal(
                    archive['observations'][:, HAND_START:HAND_START+10], hands[seat]):
                raise ValueError(f'Hand and causal observation disagree for {seat}')
    expected_rotations = sum(info.get('confirmed_rotations', 0) for info in entry['seats'].values())
    if counts['confirmed_rotation'] != expected_rotations:
        raise ValueError('Rotation receipts disagree with reconstructed events')
    folder.mkdir()
    np.savez_compressed(folder/'windows.npz', frames=frames, hands=hands, history=history,
                        direction_candidates=movement, card_pressed=card_pressed)
    chains = settlement.finish()
    with gzip.open(folder/'events.json.gz', 'wt', encoding='utf-8') as stream:
        json.dump(dict(labels=labels, settlements=chains, unresolved_settlements=errors), stream)
    return dict(seed=entry['seed'], split=entry['split'], source=str(source), source_hashes=source_hashes,
                frames=end, counts=dict(counts, confirmed_cast=len(targets), movement_windows=int(movement.any(2).sum()),
                                        multi_root_chains=sum(len(c['attack_instances']) > 1 for c in chains['chains']),
                                        unresolved_settlements=len(errors)),
                files={name: sha256(folder/name) for name in ('windows.npz', 'events.json.gz')})


def export_verified_match(row, root):
    target = root/str(row['seed'])
    if not target.exists():
        pending = target.with_suffix('.pending')
        if pending.exists():
            stamp = datetime.now().strftime('%Y%m%dT%H%M%S%f')
            pending.rename(pending.with_suffix(f'.incomplete-{stamp}'))
        receipt = export_match(row, pending)
        atomic_json(pending/'receipt.json', receipt)
        pending.rename(target)
    receipt = json.loads((target/'receipt.json').read_bytes())
    if (receipt['seed'] != row['seed'] or receipt['source'] != str(Path(row['folder']))
            or receipt['source_hashes'] != (row['sidecar_files'] | row['observation_files'])
            or any(sha256(target/name) != digest for name, digest in receipt['files'].items())):
        raise ValueError(f'Existing receipt failed verification for {row["seed"]}')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ledger', type=Path)
    parser.add_argument('output', type=Path)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--seed', type=int, action='append')
    selection.add_argument('--all', action='store_true')
    parser.add_argument('--workers', type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    ledger = json.loads(args.ledger.read_bytes())
    rows = [row for row in ledger['accepted'] if args.all or row['seed'] in args.seed]
    seeds = [row['seed'] for row in rows]
    if (len(set(seeds)) != len(rows) or (args.seed and len(rows) != len(args.seed))
            or len(rows) > 1000 or any(row['partial_match'] for row in rows)):
        raise ValueError('Expected unique complete accepted BO3 archives')
    args.output.mkdir(exist_ok=args.resume)
    receipts = []
    report_path = args.output/'report.json'
    report = dict(status='RUNNING', accepted=0, target=len(rows), ledger=str(args.ledger),
                  ledger_sha256=sha256(args.ledger), missing=sorted(set(ledger['target'])-set(seeds)) if args.all else [])
    atomic_json(report_path, report)
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            pending = iter(rows[args.workers:])
            jobs = {pool.submit(export_verified_match, row, args.output): row['seed']
                    for row in rows[:args.workers]}
            while jobs:
                finished, _ = wait(jobs, return_when=FIRST_COMPLETED)
                for job in finished:
                    report['last_seed'] = jobs.pop(job)
                    receipts.append(job.result())
                    report['accepted'] = len(receipts)
                    atomic_json(report_path, report)
                for _ in finished:
                    row = next(pending, None)
                    if row is not None:
                        jobs[pool.submit(export_verified_match, row, args.output)] = row['seed']
        report.update(status='COMPLETE', sources=sorted(receipts, key=lambda row: row['seed']))
    except Exception as error:
        report.update(status='FAILED', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        atomic_json(report_path, report)


if __name__ == '__main__':
    main()
