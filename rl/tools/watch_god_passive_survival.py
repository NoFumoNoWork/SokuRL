"""Compact wake receipts for the six-lane frozen God/passive collection."""
import argparse
from contextlib import closing
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import time

import psutil

from soku_rl.rl.source_stream import atomic_json


def read(path):
    try:
        return json.loads(path.read_text(encoding='utf8'))
    except (OSError, ValueError):
        return {}


def alive(report):
    pid = report.get('pid')
    created = report.get('pid_created')
    try:
        return bool(pid and created and psutil.Process(pid).create_time() == created)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def counts(database):
    with closing(sqlite3.connect(database, timeout=30)) as db:
        values = dict(db.execute('SELECT status, COUNT(*) FROM jobs GROUP BY status'))
    return {key:values.get(key, 0) for key in ('PENDING', 'CLAIMED', 'DONE')}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--codex-exe', type=Path, required=True)
    ap.add_argument('--thread', default=os.environ.get('CODEX_THREAD_ID'), required=False)
    ap.add_argument('--interval', type=int, default=3600)
    args = ap.parse_args()
    root = args.root.resolve()
    if not args.thread or not args.codex_exe.is_file() or args.interval < 60:
        ap.error('Existing desktop Codex CLI, thread and interval>=60 required')
    db_path = root/'queue.sqlite'
    if not db_path.is_file():
        ap.error('Run queue is missing')
    wake = root/'wake'
    wake.mkdir(exist_ok=True)
    state_path = wake/'watcher.json'
    if state_path.exists() and alive(read(state_path)):
        raise RuntimeError('Watch process already active')
    atomic_json(state_path, dict(pid=os.getpid(), pid_created=psutil.Process().create_time()))
    shanghai = timezone(timedelta(hours=8))

    def emit(event_id, detail):
        path = wake/f'{event_id}.json'
        if path.exists():
            return
        message = f'【自动唤醒】{event_id}。{detail} 核实际账本与各路状态，按PLAN处理；已处理ID跳过。'
        value = dict(id=event_id, time=datetime.now(shanghai).isoformat(timespec='seconds'),
                     message=message, queued=False)
        atomic_json(path, value)
        try:
            result = subprocess.run([str(args.codex_exe), 'queue', '--thread', args.thread,
                '--resume', '--message', message], capture_output=True, text=True,
                encoding='utf8', errors='replace', timeout=30)
            value.update(exit_code=result.returncode, queued=(result.returncode == 0 and
                'Queued message' in result.stdout), stderr=result.stderr[-500:])
        except (OSError, subprocess.TimeoutExpired) as error:
            value['error'] = str(error)
        atomic_json(path, value)

    next_tick = time.time()+args.interval
    seen_faults = set()
    start_delivered = False
    while True:
        tally = counts(db_path)
        worker_dirs = read(wake/'active-workers.json')
        workers = [read(root/worker_dirs.get(str(slot), f'worker{slot}')/'report.json')
                   for slot in range(6)]
        active = [slot for slot,row in enumerate(workers) if alive(row)]
        if not start_delivered and tally['DONE'] > 6 and len(active) == 6:
            emit('god-passive-started',
                 f'六路均在运行，已验 {tally["DONE"]}/100 BO3；继续核单路进度和异常。')
            start_delivered = True
        faults = [slot for slot,row in enumerate(workers) if row.get('status') == 'FAILED' or
                  (row.get('status') in ('RUNNING','PREPARING') and not alive(row))]
        for slot in faults:
            row = workers[slot]
            fault_key = (slot, row.get('pid'))
            if fault_key not in seen_faults:
                emit(f'god-passive-worker{slot}-{row.get("pid", "unknown")}-failed',
                     f'采样 {tally["DONE"]}/100，工作路 {slot} 异常；其余有效 {len(active)}/6。')
                seen_faults.add(fault_key)
        if tally['DONE'] == 100 and all(row.get('status') == 'PASS' and
                row.get('native_closed') is True and row.get('dll_restored') is True
                for row in workers):
            emit('god-passive-100-complete', '100/100 BO3 全部落盘，六路已退出；核原档、存活分布和私有回收。')
            break
        if (root/'STOP').exists() and not active:
            emit('god-passive-stopped', f'按停止文件结束，已完成 {tally["DONE"]}/100。')
            break
        if not active and all(row for row in workers) and tally['DONE'] < 100:
            emit('god-passive-incomplete',
                 f'六路已退出但仅 {tally["DONE"]}/100；核失败与已认领未完成的场次。')
            break
        if time.time() >= next_tick:
            emit(f'god-passive-hour-{int(time.time()//args.interval)}',
                 f'采样 {tally["DONE"]}/100，待派 {tally["PENDING"]}、在途 {tally["CLAIMED"]}，有效工作路 {len(active)}/6。')
            next_tick = time.time()+args.interval
        time.sleep(15)


if __name__ == '__main__':
    main()
