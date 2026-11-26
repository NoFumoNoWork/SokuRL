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
from runtime_storage import ARCHIVES


def read(path):
    return json.loads(path.read_bytes())


def wait_for_cleanup(game, timeout=90):
    path = game / 'private-archive-cleanup.json'
    deadline = time.monotonic() + timeout
    while True:
        try:
            receipt = read(path)
            break
        except (FileNotFoundError, json.JSONDecodeError) as error:
            if time.monotonic() >= deadline:
                raise TimeoutError(f'Private archive cleanup receipt unavailable at {path}') from error
            time.sleep(0.5)
    if (receipt['status'] != 'REMOVED_PRIVATE_ARCHIVES'
            or receipt.get('source_game_modified') is not False
            or sorted(Path(name).as_posix() for name in receipt['removed']) != sorted(ARCHIVES)
            or any((game / name).exists() for name in ARCHIVES)):
        raise RuntimeError(f'Private archives were not reclaimed at {game}')


def accept(output, count, roles, *, status='COMPLETE', initial=None, frozen=False,
           lane_roles=None, external_stop=False, passive_goal=None):
    path = output / 'report.json'
    report = read(path)
    if (report['status'] != status or len(report['games']) != count or
            not report.get('bridge_verified') or not report.get('native_closed') or
            report['inputs'].get('architecture') != SHARED_TARGET_CARD_ARCHITECTURE):
        raise RuntimeError(f'Unexpected run status or identity at {path}')
    games = report['games']
    by_lane = Counter(row['lane_id'] for row in games)
    if passive_goal is not None:
        if (report.get('passive_match_goal') != passive_goal
                or report['inputs'].get('passive_match_goal') != passive_goal
                or 'phase_lane_quotas' in report or roles['MarisaPassive'] != passive_goal):
            raise RuntimeError('Wrong passive-only match goal or final count')
    elif external_stop:
        quotas = report['inputs'].get('phase_lane_quotas')
        if (report.get('external_stop_at') != count or not quotas or len(quotas) != 1
                or len(quotas[0]) != 6 or set(by_lane) != set(range(6))
                or any(by_lane[i] > quota for i, quota in enumerate(quotas[0]))):
            raise RuntimeError('The mixed run did not stop at the requested boundary')
    elif by_lane != {lane: count // 6 for lane in range(6)}:
        raise RuntimeError('Wrong lane totals')
    if Counter(row['role'] for row in games) != roles:
        raise RuntimeError('Wrong opponent totals')
    for row in games:
        if (row['learner_seat'] != row['lane_id'] % 2 or row.get('source_truncated')
                or max(row['scores']) != 2
                or (lane_roles is not None and row['role'] != lane_roles[row['lane_id']])):
            raise RuntimeError('Wrong lane opponent, seat or invalid native BO3 settlement')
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

    wait_for_cleanup(output / 'game')
    wins = Counter(row['role'] for row in games if row['outcome'] == f"p{row['learner_seat'] + 1}_win")
    details = dict(report=str(path), checkpoint=str(receipt), updates=checkpoint['updates'],
                   matches=dict(roles), wins={role: wins[role] for role in roles},
                   status=status, frozen=frozen)
    if external_stop or passive_goal is not None:
        details['lane_matches'] = dict(by_lane)
    if len(roles) > 1:
        mixed_updates = sum(len(cycle.get('role_decisions', {})) == 2
                            for cycle in report['cycles'] if cycle['updates'] > source_updates)
        if not mixed_updates:
            raise RuntimeError('No PPO rollout received both opponents')
        details['cycles_with_both_roles'] = mixed_updates
    return receipt, details


def wait_for_switch(mixed, count, timeout=7200):
    deadline = time.monotonic() + timeout
    path = mixed / 'report.json'
    while True:
        report = read(path)
        if report['status'] == 'STOPPED' and len(report['games']) == count:
            return Counter(row['role'] for row in report['games'])
        if report['status'] != 'RUNNING' or len(report['games']) > count:
            raise RuntimeError(f"Cannot switch at {count}: {report['status']} with {len(report['games'])} matches")
        if time.monotonic() >= deadline:
            raise TimeoutError(f'Timed out waiting for the original mixed run to stop at {count}')
        time.sleep(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('bridge', type=Path)
    parser.add_argument('god', type=Path)
    parser.add_argument('frozen', type=Path)
    parser.add_argument('mixed', type=Path)
    parser.add_argument('ledger', type=Path)
    parser.add_argument('--bridge-sha', required=True)
    parser.add_argument('--resume-after-god', action='store_true',
                        help='Reverify the completed 150-match stage and start a fresh frozen check.')
    parser.add_argument('--swap-at', type=int, help='Continue the 600-BO3 budget with four God lanes at this stop')
    parser.add_argument('--swapped-output', type=Path, help='Fresh run directory for the remaining BO3s')
    args = parser.parse_args()

    god = args.god.resolve()
    frozen = args.frozen.resolve()
    mixed = args.mixed.resolve()
    if args.resume_after_god and (frozen.exists() or mixed.exists()):
        parser.error('--resume-after-god requires fresh frozen and mixed output directories')
    if (args.swap_at is None) != (args.swapped_output is None):
        parser.error('--swap-at and --swapped-output are required together')
    if args.swap_at is not None:
        swapped = args.swapped_output.resolve()
        if (args.resume_after_god or not 0 < args.swap_at < 600 or args.swap_at % 30
                or swapped.exists() or read(mixed / 'stop-at.json')['stop_at'] != args.swap_at):
            parser.error('Switch requires an armed multiple-of-30 stop and a new output directory')
    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    completed = read(args.ledger)['completed'] if args.resume_after_god and args.ledger.exists() else {}
    ledger = dict(status='RUNNING', phase='god150', completed=completed, source=source,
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

    try:
        if args.swap_at is not None:
            ledger.update(phase='waiting_for_mix_switch', switch_at=args.swap_at,
                          before_switch=str(mixed), after_switch=str(swapped), total_matches=600)
            atomic_json(args.ledger, ledger)
            parent, ledger['completed']['god150'] = accept(god, 150, {'MarisaGod': 150})
            _, ledger['completed']['god_frozen24'] = accept(
                frozen, 24, {'MarisaGod': 24}, initial=parent, frozen=True)
            roles = wait_for_switch(mixed, args.swap_at)
            parent, ledger['completed']['before_switch'] = accept(
                mixed, args.swap_at, roles, status='STOPPED', initial=parent, external_stop=True,
                lane_roles=('MarisaPassive',)*4 + ('MarisaGod',)*2)
            ledger['phase'] = 'mixed_god4'
            atomic_json(args.ledger, ledger)
            remaining = 600 - args.swap_at
            train(swapped, ['--seed', '2026112654', '--full-mix-arm', 'god4', '--matches', str(remaining),
                            '--passive-profile', 'responsive_keepaway', '--initial-checkpoint', str(parent)])
            _, ledger['completed']['after_switch'] = accept(
                swapped, remaining, {'MarisaGod': remaining * 2 // 3, 'MarisaPassive': remaining // 3},
                initial=parent, lane_roles=('MarisaGod',)*4 + ('MarisaPassive',)*2)
            ledger.update(status='COMPLETE', phase='done')
            return

        if not args.resume_after_god:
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
