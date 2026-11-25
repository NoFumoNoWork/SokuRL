"""Resume-safe six-lane Marisa damage curriculum over verified BO3 runs.

Each child run has its own immutable input checkpoint and output directory.
The scheduler never counts a partial child, frozen test, or pilot as training.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


GOALS = (1000, 3000, 6000, 10000)
PASSIVE_BLOCK = 30
PASSIVE_BLOCKS_PER_CYCLE = 10
GOD_BLOCK = 150
FROZEN_PASSIVE = 12
FROZEN_GOD = 30


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    pending = path.with_suffix('.pending.json')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    pending.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(part)
    return digest.hexdigest()


def wins(report):
    return sum(row['scores'][row['learner_seat']] == 2 for row in report['games'])


def record_god_retention(manifest, checkpoint, result):
    if (result['wins'] < 18 and not any(row['checkpoint'] == str(checkpoint)
                                       for row in manifest['god_retention_alerts'])):
        manifest['god_retention_alerts'].append(dict(checkpoint=str(checkpoint),
                                                     wins=result['wins'], total=30))


def await_cleanup_receipt(folder, timeout_seconds=60):
    """The independent private-runtime cleaner can finish after the child exits."""
    path = folder / 'game' / 'private-archive-cleanup.json'
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            return read(path)
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            if time.monotonic() >= deadline:
                raise RuntimeError(f'{folder.name}: private archive cleanup receipt missing or incomplete') from exc
            time.sleep(.25)


def verify_run(folder, *, role, matches, frozen, source, goal=None,
               opponent_start_hp=10000, opponent_start_edge=False,
               corner_opening_distance=0, passive_profile=None, fixed_weather=None):
    report = read(folder / 'report.json')
    if report['status'] != 'COMPLETE' or len(report['games']) != matches:
        raise RuntimeError(f'{folder.name}: child did not complete exactly {matches} BO3')
    if not report.get('native_closed') or not report.get('bridge_verified'):
        raise RuntimeError(f'{folder.name}: native process/Bridge recovery unverified')
    cleanup = await_cleanup_receipt(folder)
    if (cleanup['status'] != 'REMOVED_PRIVATE_ARCHIVES' or len(cleanup['removed']) != 6
            or cleanup['source_game_modified']):
        raise RuntimeError(f'{folder.name}: private game archive recovery differs')
    if report['initial_checkpoint']['sha256'] != sha(source):
        raise RuntimeError(f'{folder.name}: source checkpoint identity changed')
    lanes = Counter(row['lane_id'] for row in report['games'])
    if lanes != Counter({i: matches // 6 for i in range(6)}):
        raise RuntimeError(f'{folder.name}: six-lane completion differs')
    if report['inputs'].get('paired_seeds') is not True:
        raise RuntimeError(f'{folder.name}: paired-seed contract missing')
    if report['inputs'].get('fixed_weather') != fixed_weather:
        raise RuntimeError(f'{folder.name}: fixed weather differs')
    if report['inputs'].get('opponent_start_hp', 10000) != opponent_start_hp:
        raise RuntimeError(f'{folder.name}: opponent start HP differs')
    expected_profile = passive_profile or (
        'corner_reactive_guard' if opponent_start_edge else 'responsive_keepaway')
    if (report['inputs'].get('opponent_start_edge', False) != opponent_start_edge
            or report['inputs'].get('corner_opening_distance', 0) != corner_opening_distance
            or report['inputs'].get('passive_profile') != expected_profile):
        raise RuntimeError(f'{folder.name}: opponent profile or edge placement differs')
    seeds = {(row['lane_id'], row['context']['match_ordinal']):
             (row['context']['world_seed'], row['context']['opponent_seed'])
             for row in report['games']}
    for ordinal in range(matches // 6):
        for left in (0, 2, 4):
            if seeds[left, ordinal] != seeds[left+1, ordinal]:
                raise RuntimeError(f'{folder.name}: seat pair seeds differ')
    for row in report['games']:
        if (row['role'] != role or row['learner_seat'] != row['lane_id'] % 2
                or not any(n == 2 for n in row['scores'])
                or row['context'].get('damage_goal_hp') != goal
                or row['context'].get('opponent_start_hp', 10000) != opponent_start_hp
                or row['context'].get('opponent_start_edge', False) != opponent_start_edge
                or row['context'].get('corner_opening_distance', 0) != corner_opening_distance):
            raise RuntimeError(f'{folder.name}: role, seat, score or goal differs')
        if any(r['reason'] == 'timeout' and r['duration_frames'] != 7200 for r in row['rounds']):
            raise RuntimeError(f'{folder.name}: timeout did not occur at 7200F')
        if goal is None and any(r['reason'] == 'damage_goal' for r in row['rounds']):
            raise RuntimeError(f'{folder.name}: goal intervention leaked into God phase')
        if goal is not None and any(r['reason'] == 'damage_goal'
                                    and r['hp_at_settlement'][1-row['learner_seat']] > 10000-goal
                                    for r in row['rounds']):
            raise RuntimeError(f'{folder.name}: premature damage-goal settlement')
        if goal == 10000 and any(r['reason'] == 'damage_goal' for r in row['rounds']):
            raise RuntimeError(f'{folder.name}: full-HP goal must require native KO')
    if opponent_start_hp != 10000:
        patches = report.get('opponent_hp_patches', [])
        if (len(patches) != sum(len(row['rounds']) for row in report['games'])
                or len({(p['slot'], p['pid'], p['segment'], p['round']) for p in patches}) != len(patches)
                or any(p['before'] != 10000 or p['after'] != opponent_start_hp
                       or p['seat'] != 1-p['slot'] % 2 for p in patches)):
            raise RuntimeError(f'{folder.name}: native round-start HP patch receipts differ')
        expected = {(row['lane_id'], row['context']['native_pid'], row['context']['native_segment'],
                     part['round'], part['start_frame']) for row in report['games'] for part in row['rounds']}
        actual = {(p['slot'], p['pid'], p['segment'], p['round'], p['frame']) for p in patches}
        if actual != expected:
            raise RuntimeError(f'{folder.name}: native HP patch and settled rounds differ')
        if opponent_start_edge and any(
                p['after_x'] != (1240. if p['seat'] == 1 else 40.)
                or p['after_y'] != 0.
                or p['facing'] != (-1 if p['seat'] == 1 else 1)
                or p.get('confirmed_frame') != p['frame']+2
                or p.get('confirmed_hp') != opponent_start_hp
                or p.get('confirmed_x') != p['after_x']
                or p.get('opening_distance', 0) != corner_opening_distance
                or (corner_opening_distance and
                    (p.get('learner_after_x') != 640.
                     or not p.get('opening_placement_frames')
                     or p.get('opening_placed_frame') != p['opening_placement_frames'][-1]
                     or p['opening_placed_frame'] > p['frame']+61
                     or (p['frame'] == 0 and p['opening_placement_frames'] != [61])))
                for p in patches):
            raise RuntimeError(f'{folder.name}: board-edge receipts differ')
        if opponent_start_edge and any(
                part['damage_dealt'] > opponent_start_hp
                for row in report['games'] for part in row['rounds']):
            raise RuntimeError(f'{folder.name}: round damage includes a start-HP reset or patch')
    receipt = report['checkpoint']
    if receipt['completed'] != matches or sha(Path(receipt['path'])) != receipt['sha256']:
        raise RuntimeError(f'{folder.name}: checkpoint receipt invalid')
    saved = read(Path(receipt['path']))
    if (len(saved['games']) != matches or sha(Path(saved['model'])) != saved['model_sha256']
            or sha(Path(saved['rng'])) != saved['rng_sha256']):
        raise RuntimeError(f'{folder.name}: model or RNG invalid')
    old = read(source)
    if frozen and saved['updates'] != old['updates']:
        raise RuntimeError(f'{folder.name}: frozen evaluation updated PPO')
    if not frozen and saved['updates'] <= old['updates']:
        raise RuntimeError(f'{folder.name}: training did not update PPO')
    return dict(name=folder.name, role=role, matches=matches, wins=wins(report),
                frozen=frozen, goal=goal, checkpoint=receipt['path'],
                checkpoint_sha256=receipt['sha256'], updates=saved['updates'])


def start_hp_for(args, name, role):
    start_hp = getattr(args, 'opponent_start_hp', 10000)
    if role != 'MarisaPassive' or start_hp == 10000:
        return 10000
    cycle, block = int(name[5]), int(name.split('passive')[1][:2])
    ordinal = (cycle-1)*PASSIVE_BLOCKS_PER_CYCLE+block
    return start_hp if ordinal > args.opponent_start_hp_after_block else 10000


def weather_for(args, name):
    return ('clear' if (getattr(args, 'force_clear_jobs', False) or
                        (getattr(args, 'fixed_clear_cycle2', False) and name.startswith('cycle2-')))
            else None)


def run_job(args, manifest, name, *, role, matches, frozen, source, seed, goal=None):
    fixed_weather = weather_for(args, name)
    opponent_start_hp = start_hp_for(args, name, role)
    opponent_start_edge = bool(getattr(args, 'opponent_start_edge', False)
                               and opponent_start_hp != 10000)
    corner_opening_distance = 600 if opponent_start_edge else 0
    prior = next((row for row in manifest['jobs'] if row['name'] == name), None)
    if prior is not None:
        if (prior['role'], prior['matches'], prior['frozen'], prior['goal']) != (role, matches, frozen, goal):
            raise RuntimeError(f'{name}: recorded job inputs differ')
        checked = verify_run(args.output / name, role=role, matches=matches, frozen=frozen,
                             source=source, goal=goal, opponent_start_hp=opponent_start_hp,
                             opponent_start_edge=opponent_start_edge,
                             corner_opening_distance=corner_opening_distance,
                             fixed_weather=fixed_weather)
        if checked != prior:
            raise RuntimeError(f'{name}: completed job differs from its manifest receipt')
        return prior
    folder = args.output / name
    command = [str(args.python), '-B', 'rl/run.py', 'train_target_card_bo3',
               str(args.named_model), str(args.bridge), str(folder), '--bridge-sha', args.bridge_sha,
               '--initial-checkpoint', str(source), '--single-role', role, '--matches', str(matches),
               '--lane-count', '6', '--round-limit', '7200', '--passive-profile',
               ('corner_reactive_guard' if opponent_start_edge else 'responsive_keepaway'),
               '--safety-frames', '50000', '--seed', str(seed)]
    if frozen:
        command.append('--frozen')
    if fixed_weather is not None:
        command += ['--fixed-weather', fixed_weather]
    if goal is not None:
        command += ['--damage-goal-hp', str(goal)]
    if opponent_start_hp != 10000:
        command += ['--opponent-start-hp', str(opponent_start_hp)]
    if opponent_start_edge:
        command.append('--opponent-start-edge')
        command += ['--corner-opening-distance', str(corner_opening_distance)]
    if folder.exists():
        state = read(folder / 'report.json')
        if state['status'] == 'COMPLETE':
            pass
        elif state['status'] in ('FAILED', 'STOPPED') and state.get('native_closed'):
            command.append('--resume')
        else:
            raise RuntimeError(f'{name}: existing child cannot safely resume: {state["status"]}')
    else:
        manifest['active_job'] = name
        write(args.output / 'manifest.json', manifest)
    if not folder.exists() or '--resume' in command:
        result = subprocess.run(command, cwd=args.workspace, check=False)
        if result.returncode:
            raise RuntimeError(f'{name}: child exited {result.returncode}; inspect its report')
    row = verify_run(folder, role=role, matches=matches, frozen=frozen, source=source,
                     goal=goal, opponent_start_hp=opponent_start_hp,
                     opponent_start_edge=opponent_start_edge,
                     corner_opening_distance=corner_opening_distance,
                     fixed_weather=fixed_weather)
    manifest['jobs'].append(row)
    manifest['active_job'] = None
    write(args.output / 'manifest.json', manifest)
    return row


def execute(args):
    args.output.mkdir(parents=False, exist_ok=args.resume)
    path = args.output / 'manifest.json'
    if args.resume:
        manifest = read(path)
        if (manifest['source_sha256'] != sha(args.source)
                or manifest['bridge_sha256'] != args.bridge_sha):
            raise RuntimeError('Resume source or Bridge differs')
        requested = dict(after_block=args.opponent_start_hp_after_block,
                         start_hp=args.opponent_start_hp, edge=args.opponent_start_edge,
                         opening_distance=600 if args.opponent_start_edge else 0)
        recorded = manifest.get('opponent_hp_change')
        if recorded is not None and recorded != requested:
            raise RuntimeError('Resume opponent HP transition differs')
        if recorded is None and args.opponent_start_hp != 10000:
            if (args.opponent_start_hp_after_block != 8
                    or manifest['train_matches'] not in (210, 240)
                    or (args.output / 'cycle1-passive09').exists()):
                raise RuntimeError('Opponent HP transition must begin after completed block 08')
            manifest['opponent_hp_change'] = requested
        expected_weather_change = (dict(start_job='cycle2-passive01',
                                        weather='clear') if args.fixed_clear_cycle2 else None)
        recorded_weather_change = manifest.get('weather_change')
        if recorded_weather_change is not None and recorded_weather_change != expected_weather_change:
            raise RuntimeError('Resume fixed-weather transition differs')
        if expected_weather_change is not None and recorded_weather_change is None:
            if (manifest['train_matches'] != 450
                    or manifest['active_job'] != 'cycle2-passive01'
                    or (args.output / 'cycle2-passive01').exists()):
                raise RuntimeError('Fixed Clear must begin at a fresh cycle2-passive01 after 450 verified matches')
            manifest['weather_change'] = expected_weather_change
        if manifest['status'] == 'COMPLETE':
            return
        manifest['status'] = 'RUNNING'
        manifest.pop('error', None)
        write(path, manifest)
    else:
        manifest = dict(status='RUNNING', source=str(args.source),
                        source_sha256=sha(args.source), bridge_sha256=args.bridge_sha,
                        jobs=[], active_job=None, train_matches=0, goal_index=0,
                        milestone_checkpoints={}, god_retention_alerts=[],
                        weather_change=(dict(start_job='cycle2-passive01', weather='clear')
                                        if args.fixed_clear_cycle2 else None),
                        opponent_hp_change=dict(after_block=args.opponent_start_hp_after_block,
                                                start_hp=args.opponent_start_hp,
                                                edge=args.opponent_start_edge,
                                                opening_distance=600 if args.opponent_start_edge else 0))
        write(path, manifest)
    source = args.source
    for cycle in range(2):
        if cycle == 0:
            baseline = run_job(args, manifest, 'frozen-god-baseline', role='MarisaGod',
                               matches=FROZEN_GOD, frozen=True, source=source, seed=2026112301)
            manifest['god_baseline_wins'] = baseline['wins']
            write(path, manifest)
        for block in range(PASSIVE_BLOCKS_PER_CYCLE):
            prefix = f'cycle{cycle+1}-passive{block+1:02d}'
            previous = next((r for r in manifest['jobs'] if r['name'] == prefix), None)
            goal = previous['goal'] if previous is not None else GOALS[manifest['goal_index']]
            train = run_job(args, manifest, prefix, role='MarisaPassive',
                            matches=PASSIVE_BLOCK, frozen=False, source=source,
                            seed=2026112310 + cycle*100 + block, goal=goal)
            source = Path(train['checkpoint'])
            manifest['train_matches'] = cycle*450 + block*30 + 30
            write(path, manifest)
            if train['wins'] > 24:
                frozen = run_job(args, manifest, prefix+'-frozen', role='MarisaPassive',
                                 matches=FROZEN_PASSIVE, frozen=True, source=source,
                                 seed=2026112350 + GOALS.index(goal), goal=goal)
                if frozen['wins'] >= 10 and manifest['goal_index'] <= GOALS.index(goal):
                    if goal in (6000, 10000):
                        milestone = ('corner500KO' if goal == 10000
                                     and start_hp_for(args, prefix, 'MarisaPassive') == 500
                                     and args.opponent_start_edge else str(goal))
                        if milestone not in manifest['milestone_checkpoints']:
                            retained = run_job(args, manifest, prefix+'-frozen-god', role='MarisaGod',
                                               matches=FROZEN_GOD, frozen=True, source=source,
                                               seed=2026112301)
                            manifest['milestone_checkpoints'][milestone] = str(source)
                            record_god_retention(manifest, source, retained)
                    manifest['goal_index'] = min(len(GOALS)-1, GOALS.index(goal)+1)
                write(path, manifest)
        god = run_job(args, manifest, f'cycle{cycle+1}-god', role='MarisaGod',
                      matches=GOD_BLOCK, frozen=False, source=source, seed=2026112390+cycle)
        source = Path(god['checkpoint'])
        manifest['train_matches'] = (cycle+1)*450
        retained = run_job(args, manifest, f'cycle{cycle+1}-god-frozen', role='MarisaGod',
                           matches=FROZEN_GOD, frozen=True, source=source, seed=2026112301)
        record_god_retention(manifest, source, retained)
        write(path, manifest)
    if manifest['train_matches'] != 900:
        raise RuntimeError('Expected exactly 900 training matches')
    manifest['status'] = 'COMPLETE'
    manifest['final_checkpoint'] = str(source)
    write(path, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--named-model', type=Path, required=True)
    parser.add_argument('--bridge', type=Path, required=True)
    parser.add_argument('--bridge-sha', required=True)
    parser.add_argument('--workspace', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--python', type=Path, default=Path(sys.executable))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--opponent-start-hp', type=int, default=10000)
    parser.add_argument('--opponent-start-hp-after-block', type=int, default=0)
    parser.add_argument('--opponent-start-edge', action='store_true')
    parser.add_argument('--fixed-clear-cycle2', action='store_true',
                        help='Lock all second-cycle training and frozen trials to native Clear weather')
    args = parser.parse_args()
    if (args.output.exists() != args.resume or sha(args.bridge) != args.bridge_sha
            or not 1 <= args.opponent_start_hp <= 10000
            or not 0 <= args.opponent_start_hp_after_block < 20
            or (args.opponent_start_hp == 10000 and args.opponent_start_hp_after_block != 0)
            or (args.opponent_start_edge and args.opponent_start_hp != 500)):
        parser.error('Output existence or Bridge SHA differs')
    try:
        execute(args)
    except BaseException as exc:
        path = args.output / 'manifest.json'
        if path.exists():
            manifest = read(path)
            manifest['status'] = 'FAILED'
            manifest['error'] = f'{type(exc).__name__}: {exc}'
            write(path, manifest)
        raise


if __name__ == '__main__':
    main()
