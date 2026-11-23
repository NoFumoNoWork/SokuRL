"""Compact task wakeups for the six-lane damage curriculum scheduler."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import time
from uuid import UUID

import psutil


ROOT = Path(__file__).resolve().parents[2]


def read(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def game_processes(folder):
    prefix = str((folder / 'game').resolve()).lower() + os.sep
    count = 0
    for process in psutil.process_iter(['name', 'exe']):
        try:
            if ((process.info['name'] or '').lower() == 'th123.exe'
                    and (process.info['exe'] or '').lower().startswith(prefix)):
                count += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return count


def active_state(output, manifest):
    name = manifest.get('active_job')
    if not name:
        return None
    folder = output / name
    report = read(folder / 'report.json')
    if not report:
        return dict(name=name, status='PREPARING', games=0, wins=0, expected=6,
                    processes=game_processes(folder), cycles=0)
    games = report.get('games', [])
    quota = report.get('quota', 0) // 6
    counts = Counter(row['lane_id'] for row in games)
    expected = sum(counts[lane] < quota for lane in range(6)) if quota else 6
    by_lane = {(row['lane_id'], row['context']['match_ordinal']): row for row in games}
    identity_errors = []
    if report.get('inputs', {}).get('paired_seeds') is not True:
        identity_errors.append('paired-seed contract absent')
    for row in games:
        lane = row['lane_id']
        if row['learner_seat'] != lane % 2 or counts[lane] > quota:
            identity_errors.append(f'lane {lane} seat/quota mismatch')
        partner = by_lane.get((lane ^ 1, row['context']['match_ordinal']))
        if partner and (row['context']['world_seed'], row['context']['opponent_seed']) != (
                partner['context']['world_seed'], partner['context']['opponent_seed']):
            identity_errors.append(f'lane pair {lane // 2} seed mismatch')
    return dict(name=name, status=report.get('status'), games=len(games),
                wins=sum(row['scores'][row['learner_seat']] == 2 for row in games),
                expected=expected, processes=game_processes(folder),
                cycles=len(report.get('cycles', [])), identity_errors=sorted(set(identity_errors)))


def queue(root, cli, thread, event_id, detail):
    path = root / f'{event_id}.json'
    if path.exists():
        event = read(path)
        if event.get('queued'):
            return
    else:
        event = dict(id=event_id, message=f'【自动唤醒】{event_id}。{detail} '
                     '核实际账本、六路有效配额和停止条件；已处理ID跳过。',
                     queued=False, attempts=[])
    if event['attempts'] and time.time() - event['attempts'][-1]['time'] < 60:
        return
    path.write_text(json.dumps(event, ensure_ascii=False, indent=2), encoding='utf-8')
    receipt = dict(time=time.time())
    try:
        done = subprocess.run([str(cli), 'queue', '--thread', thread, '--resume',
                               '--message', event['message']], cwd=ROOT,
                              capture_output=True, encoding='utf-8', errors='replace', timeout=30)
        receipt.update(code=done.returncode, stdout=done.stdout, stderr=done.stderr)
        event['queued'] = done.returncode == 0 and 'Queued message' in done.stdout
    except (OSError, subprocess.TimeoutExpired) as exc:
        receipt['error'] = f'{type(exc).__name__}: {exc}'
    event['attempts'].append(receipt)
    pending = path.with_suffix('.pending.json')
    pending.write_text(json.dumps(event, ensure_ascii=False, indent=2), encoding='utf-8')
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--codex-exe', type=Path, required=True)
    parser.add_argument('--thread', required=True)
    parser.add_argument('--resume', action='store_true',
                        help='Use a fresh wake directory for an existing scheduler output')
    parser.add_argument('scheduler', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    thread = str(UUID(args.thread))
    command = args.scheduler[1:] if args.scheduler[:1] == ['--'] else args.scheduler
    if (not command or not args.codex_exe.is_file() or args.root.exists()
            or args.output.exists() != args.resume):
        parser.error('Fresh wake directory, matching output state, codex executable and scheduler required')
    args.root.mkdir(parents=True)
    with (args.root / 'stdout.log').open('wb') as stdout, (args.root / 'stderr.log').open('wb') as stderr:
        worker = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr)
        (args.root / 'owner.json').write_text(json.dumps(dict(pid=os.getpid(),
            scheduler_pid=worker.pid, output=str(args.output)), indent=2), encoding='utf-8')
        last_hour = time.time()
        last_cycles = None
        last_job = None
        last_progress = time.time()
        gap_since = None
        # Resumed schedulers already have receipts for earlier milestones.
        seen_milestones = set(read(args.output / 'manifest.json').get('milestone_checkpoints', {}))
        anomaly_sent = False
        while worker.poll() is None:
            manifest = read(args.output / 'manifest.json')
            current = active_state(args.output, manifest) if manifest else None
            if current and current['status'] == 'RUNNING':
                if current['identity_errors']:
                    queue(args.root, args.codex_exe, thread,
                          f'identity-{current["name"]}',
                          f'当前子运行身份异常：{", ".join(current["identity_errors"])}；立刻核账。')
                if current['name'] != last_job:
                    last_job, last_cycles = current['name'], None
                    last_progress, gap_since, anomaly_sent = time.time(), None, False
                if current['cycles'] != last_cycles:
                    last_cycles, last_progress = current['cycles'], time.time()
                    anomaly_sent = False
                if current['processes'] < current['expected'] and current['cycles']:
                    gap_since = gap_since or time.time()
                else:
                    gap_since = None
                if (not anomaly_sent and (gap_since and time.time()-gap_since > 60
                                          or time.time()-last_progress > 180)):
                    queue(args.root, args.codex_exe, thread, f'lane-gap-{current["name"]}',
                          f'六路中当前有效进程{current["processes"]}/{current["expected"]}，'
                          f'循环停滞或未完成路缺进程；检查该子运行。')
                    anomaly_sent = True
            else:
                gap_since = None
            for goal in manifest.get('milestone_checkpoints', {}):
                if goal not in seen_milestones:
                    label = '500HP板边KO' if goal == 'corner500KO' else f'{goal}HP'
                    queue(args.root, args.codex_exe, thread, f'goal-{goal}',
                          f'{label}冻结里程碑已落盘；核胜率、神AI保留和模型SHA。')
                    seen_milestones.add(goal)
            if time.time() - last_hour >= 3600:
                status = (f'{current["name"]} {current["games"]}局、'
                          f'胜{current["wins"]}、进程{current["processes"]}/{current["expected"]}'
                          if current else '阶段切换中')
                queue(args.root, args.codex_exe, thread, f'hour-{int(time.time()//3600)}',
                      f'训练{manifest.get("train_matches",0)}/900；{status}。')
                last_hour = time.time()
            for path in args.root.glob('*.json'):
                event = read(path)
                if event.get('id') and not event.get('queued'):
                    queue(args.root, args.codex_exe, thread, event['id'], '')
            time.sleep(10)
        manifest = read(args.output / 'manifest.json')
        result = worker.returncode
        kind = 'complete' if result == 0 and manifest.get('status') == 'COMPLETE' else 'failed'
        queue(args.root, args.codex_exe, thread, kind,
              f'训练进程已退出，代码{result}，正式训练{manifest.get("train_matches",0)}/900；'
              '核最终模型、全部子账本、六路回收与里程碑。')
        return result if kind == 'complete' else 1


if __name__ == '__main__':
    raise SystemExit(main())
