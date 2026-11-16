"""Persist numbered BO3 wakes and deliver them with the desktop Codex CLI."""

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import time
from uuid import UUID

import psutil

from soku_rl.rl.source_stream import atomic_json


ROOT = Path(__file__).resolve().parents[2]
SHANGHAI = timezone(timedelta(hours=8))
FIRST_READ = ('先读 AGENTS.md、EXPERIENCE.md（EXP）和 PLAN.md，对照已记录错误，避免重犯。'
              '先查全局与任务唤醒日志和实际账本。把所有积压事项一次处理完，逐条写回处理回执；'
              '后续排队送达的已处理事件按 ID 跳过。')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def identity(pid):
    return dict(pid=pid, created=psutil.Process(pid).create_time())


def alive(owner):
    if not owner:
        return False
    try:
        return identity(owner['pid']) == owner
    except psutil.NoSuchProcess:
        return False


def emit(folder, number, kind, detail):
    folder.mkdir(parents=True, exist_ok=True)
    event_id = f'{folder.name}-{number:06d}'
    path = folder / f'{number:06d}.json'
    if path.exists():
        return
    timestamp = datetime.now(SHANGHAI).isoformat(timespec='seconds')
    message = (f'【自动唤醒】{timestamp} 第 {number} 次，{event_id}。{FIRST_READ}'
               f' 全局与任务日志目录 {folder.parent}，本条 {path}。{detail}')
    atomic_json(path, dict(id=event_id, number=number, timestamp=timestamp, kind=kind,
                           message=message, queued=False, deliveries=[]))


def task(folder, command, ledger):
    folder.mkdir(parents=True)
    state_path = folder / 'owner.json'
    state = dict(supervisor=identity(os.getpid()), worker=None, ledger=str(ledger), written=time.time())
    atomic_json(state_path, state)
    code = None
    reason = '启动失败'
    try:
        with (folder/'stdout.log').open('wb') as stdout, (folder/'stderr.log').open('wb') as stderr:
            process = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr)
            try:
                state['worker'] = identity(process.pid)
            except psutil.NoSuchProcess:
                if process.poll() is None:
                    raise
            atomic_json(state_path, state)
            code = process.wait()
            reason = ('正常退出' if code == 0 else '报错或被终止')
    finally:
        emit(folder, 1, 'terminal', f'长任务{reason}，退出码 {code}。核对账本 {ledger}、日志和回收回执后执行 PLAN 下一步。')
    return code


def poll(root, cli, thread):
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        owner_path = folder / 'owner.json'
        if owner_path.is_file() and not (folder/'000001.json').exists():
            state = read(owner_path)
            if time.time() - state['written'] >= 15 and not any(alive(state[key]) for key in ('worker', 'supervisor')):
                emit(folder, 1, 'terminal', f'长任务及其监督进程已退出，账本 {state["ledger"]}。先核对终态和回收。')
        for path in sorted(folder.glob('[0-9]*.json')):
            event = read(path)
            if event['queued'] or (folder/f'{event["id"]}.handled').exists():
                continue
            attempts = event['deliveries']
            now = time.time()
            if attempts and now - attempts[-1]['time'] < 60:
                continue
            receipt = dict(time=now)
            try:
                result = subprocess.run([str(cli), 'queue', '--thread', thread, '--resume', '--message', event['message']],
                                        cwd=ROOT, capture_output=True, encoding='utf-8', errors='replace', timeout=30)
                receipt.update(code=result.returncode, stdout=result.stdout, stderr=result.stderr)
                event['queued'] = result.returncode == 0 and 'Queued message' in result.stdout
            except (OSError, subprocess.TimeoutExpired) as error:
                receipt['error'] = str(error)
            attempts.append(receipt)
            atomic_json(path, event)


def watch(root, cli, thread, first_delay):
    folder = root/'global'
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder/'watcher.json'
    if lock.exists():
        owner = read(lock)
        if alive(owner):
            raise RuntimeError('A global watcher is already running')
        lock.rename(folder/f'watcher-retired-{time.time_ns()}.json')
    with lock.open('x', encoding='utf-8') as stream:
        json.dump(identity(os.getpid()), stream)
    previous = sorted(folder.glob('[0-9]*.json'))
    number = int(previous[-1].stem) + 1 if previous else 1
    next_tick = (datetime.fromisoformat(read(previous[-1])['timestamp']).timestamp() + 3600
                 if previous else time.time() + first_delay)
    while not (root/'STOP').exists():
        if time.time() >= next_tick:
            plan = (ROOT/'PLAN.md').read_text(encoding='utf-8-sig').split('\n## ', 2)[1]
            emit(folder, number, 'hourly', f'总体计划和现阶段要求如下。按实际进度继续。\n\n{plan}')
            number += 1
            next_tick = time.time() + 3600
        poll(root, cli, thread)
        time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    modes = parser.add_subparsers(dest='mode', required=True)
    global_mode = modes.add_parser('global')
    global_mode.add_argument('--first-delay', type=int, default=3600)
    task_mode = modes.add_parser('task')
    task_mode.add_argument('name')
    task_mode.add_argument('--ledger', type=Path, required=True)
    task_mode.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.mode == 'task':
        if Path(args.name).name != args.name or args.name == 'global':
            parser.error('Task name must be a unique single directory component')
        command = args.command[1:] if args.command[:1] == ['--'] else args.command
        if not command:
            parser.error('Task requires a command after its name')
        return task(args.root/args.name, command, args.ledger)
    cli = Path(os.environ['CODEX_APP_RUNTIME_CLI_PATH'])
    if not cli.is_file():
        raise FileNotFoundError(cli)
    watch(args.root, cli, str(UUID(os.environ['CODEX_THREAD_ID'])), args.first_delay)


if __name__ == '__main__':
    raise SystemExit(main())
