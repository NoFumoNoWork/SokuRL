"""Run the six-lane bBBC God stage, frozen check, and full-match mixed stage."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import time

from soku_rl.rl.event_dataset import sha256
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.target_card_ppo import SHARED_TARGET_CARD_ARCHITECTURE


def read(path):
    return json.loads(path.read_bytes())


def accept(output, count, roles, *, status='COMPLETE', initial=None, frozen=False):
    path = output / 'report.json'
    report = read(path)
    if (report['status'] != status or len(report['games']) != count or
            not report.get('bridge_verified') or not report.get('native_closed') or
            report['inputs'].get('architecture') != SHARED_TARGET_CARD_ARCHITECTURE):
        raise RuntimeError(f'Unexpected run status or identity at {path}')
    games = report['games']
    if Counter(row['lane_id'] for row in games) != {lane: count // 6 for lane in range(6)}:
        raise RuntimeError('Wrong lane totals')
    if Counter(row['role'] for row in games) != roles:
        raise RuntimeError('Wrong opponent totals')
    for row in games:
        if (row['learner_seat'] != row['lane_id'] % 2 or row.get('source_truncated')
                or max(row['scores']) != 2):
            raise RuntimeError('Wrong seat or invalid native BO3 settlement')
    receipt = Path(report['checkpoint']['path'])
    checkpoint = read(receipt)
    if (sha256(receipt) != report['checkpoint']['sha256'] or checkpoint['games'] != games
            or sha256(Path(checkpoint['model'])) != checkpoint['model_sha256']
            or sha256(Path(checkpoint['rng'])) != checkpoint['rng_sha256']):
        raise RuntimeError('Checkpoint, model or RNG differs from its receipt')
    source_updates = 0
    if initial:
        source = report['initial_checkpoint']
        if Path(source['path']) != initial or sha256(initial) != source['sha256']:
            raise RuntimeError('Stage loaded the wrong parent')
        source_updates = read(initial)['updates']
    if ((frozen and checkpoint['updates'] != source_updates) or
            (not frozen and checkpoint['updates'] <= source_updates)):
        raise RuntimeError('Incorrect PPO update count')

    cleanup = output / 'game/private-archive-cleanup.json'
    for _ in range(40):
        if cleanup.is_file():
            break
        time.sleep(0.5)
    receipt_cleanup = read(cleanup)
    if receipt_cleanup['status'] != 'REMOVED_PRIVATE_ARCHIVES' or len(receipt_cleanup['removed']) != 6:
        raise RuntimeError('Private archives were not reclaimed')
    wins = Counter(row['role'] for row in games if row['outcome'] == f"p{row['learner_seat'] + 1}_win")
    details = dict(report=str(path), checkpoint=str(receipt), updates=checkpoint['updates'],
                   matches=dict(roles), wins={role: wins[role] for role in roles},
                   status=status, frozen=frozen)
    if len(roles) > 1:
        mixed_updates = sum(len(cycle.get('role_decisions', {})) == 2
                            for cycle in report['cycles'] if cycle['updates'] > source_updates)
        if not mixed_updates:
            raise RuntimeError('No PPO rollout received both opponents')
        details['cycles_with_both_roles'] = mixed_updates
    return receipt, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('bridge', type=Path)
    parser.add_argument('god', type=Path)
    parser.add_argument('frozen', type=Path)
    parser.add_argument('mixed', type=Path)
    parser.add_argument('ledger', type=Path)
    parser.add_argument('--bridge-sha', required=True)
    args = parser.parse_args()

    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    ledger = dict(status='RUNNING', phase='god150', completed={}, source=source,
                  wake_root=str(args.ledger.parent.resolve()))
    atomic_json(args.ledger, ledger)
    runner = Path(__file__).resolve().parents[1] / 'run.py'

    def train(output, options, *, resume=False):
        call = [sys.executable, '-B', str(runner), 'train_target_card_bo3', str(args.model.resolve()),
                str(args.bridge.resolve()), str(output.resolve()), '--bridge-sha', args.bridge_sha,
                '--lane-count', '6', '--round-limit', '7200', '--forward-buffer-guard', *options]
        result = subprocess.run(call + (['--resume'] if resume else []))
        if result.returncode:
            path = output / 'report.json'
            report = read(path) if path.exists() else {}
            error = report.get('error', '').lower()
            transient = ('directx-error', 'dinput-error', 'timed out', 'timeout')
            if (report.get('status') == 'FAILED' and report.get('native_closed')
                    and any(reason in error for reason in transient)):
                subprocess.run(call + ['--resume'], check=True)
            else:
                result.check_returncode()

    god = args.god.resolve()
    frozen = args.frozen.resolve()
    mixed = args.mixed.resolve()
    try:
        _, pilot = accept(god, 6, {'MarisaGod': 6}, status='STOPPED')
        ledger['completed']['startup'] = pilot
        atomic_json(args.ledger, ledger)
        train(god, ['--seed', '2026112651', '--single-role', 'MarisaGod', '--matches', '150'], resume=True)
        parent, ledger['completed']['god150'] = accept(god, 150, {'MarisaGod': 150})

        ledger['phase'] = 'god_frozen24'
        atomic_json(args.ledger, ledger)
        train(frozen, ['--seed', '2026112652', '--single-role', 'MarisaGod', '--matches', '24',
                       '--frozen', '--initial-checkpoint', str(parent)])
        _, ledger['completed']['god_frozen24'] = accept(frozen, 24, {'MarisaGod': 24}, initial=parent, frozen=True)

        ledger['phase'] = 'mixed600'
        atomic_json(args.ledger, ledger)
        train(mixed, ['--seed', '2026112653', '--full-mix-arm', 'passive4', '--passive-profile',
                      'responsive_keepaway', '--initial-checkpoint', str(parent)])
        _, ledger['completed']['mixed600'] = accept(mixed, 600, {'MarisaPassive': 400, 'MarisaGod': 200}, initial=parent)
        ledger.update(status='COMPLETE', phase='done')
    except BaseException as error:
        ledger.update(status='FAILED', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        atomic_json(args.ledger, ledger)


if __name__ == '__main__':
    main()
