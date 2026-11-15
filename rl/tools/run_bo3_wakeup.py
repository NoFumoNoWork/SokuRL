"""Run a BO3 learner and queue checkpoint and exit events to its Codex thread."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import UUID


ROOT = Path(__file__).resolve().parents[2]
TRIAL_DONE = ('100轮试跑已结束，检查更新效果，如果合适则启动800轮运行，更新效果包含是否权重变化数量级是否正常，'
              '状态读写是否正常等关键信息，并写入每200轮唤醒一次，如果报错退出也要唤醒')
RECOVER = ('保留报告和 stderr，查明并修复可恢复故障。核验最近有效 checkpoint 的模型、优化器、随机状态和场次账本后，'
           '自动续跑原计划的剩余场次，并核实进程和训练更新。资源暂不足时等待恢复再续跑。'
           '只有确实无法安全恢复时才报告阻塞。')


def read_report(output):
    try:
        return json.loads((output/'report.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def checkpoint_at(report, count):
    for entry in reversed(report.get('checkpoints', [])):
        if entry['completed_games'] != count:
            continue
        path = Path(entry['path'])
        try:
            if hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256']:
                return str(path)
        except OSError:
            pass
    return None


def ready_milestones(report, target, notified):
    resumed_at = report.get('resume', {}).get('completed', 0)
    completed = report.get('cumulative_completed', 0)
    return [count for count in range(200, target, 200)
            if resumed_at < count <= completed and count not in notified and checkpoint_at(report, count)]


def exit_event(report, target, returncode):
    count = report.get('cumulative_completed', 0)
    status = report.get('status', 'NO_REPORT')
    if (returncode == 0 and status == 'PASS_TRAINING' and count == target
            and report.get('native_closed') is True and report.get('dll_restored') is True
            and report.get('finished') and checkpoint_at(report, target)):
        return 'complete', TRIAL_DONE if target == 100 else f'BO3 已完成 {target}/{target} 场，请检查最终更新效果和 checkpoint。'
    if returncode == 0 and status == 'STOPPED':
        if report.get('stop_reason') == 'memory_pressure':
            return 'memory-pressure', f'BO3 训练因可用内存不足暂停，完成 {count}/{target} 场。{RECOVER}'
        return 'stopped', f'BO3 训练已停止，完成 {count}/{target} 场。请核对停止原因和最后可恢复节点。'
    return 'failed', (f'BO3 训练异常退出或结束校验未通过，状态 {status}，退出码 {returncode}，完成 {count}/{target} 场。'
                      f'{RECOVER}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--codex-exe', type=Path, required=True)
    parser.add_argument('--thread', default=os.environ.get('CODEX_THREAD_ID'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-round', type=int, choices=(100, 800), required=True)
    parser.add_argument('learner_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.thread or not args.codex_exe.is_file():
        parser.error('Desktop codex.exe and an explicit or inherited thread UUID are required')
    thread = str(UUID(args.thread))
    output = args.output.resolve()
    side = output.with_name(output.name+'-wake')
    if output.exists() or not output.is_relative_to(Path('P:/SokuRL/runs').resolve()):
        parser.error('Fresh P:/SokuRL/runs output required')
    forwarded = args.learner_args
    if forwarded[:1] != ['--']:
        parser.error('Put learner arguments after --')
    owned = {'--output', '--mode', '--max-round', '--serial-tasks'}
    if any(token.split('=', 1)[0] in owned for token in forwarded[1:]):
        parser.error('Output, mode, budget and serial scheduling belong to this launcher')
    side.mkdir(parents=True)

    def wake(event, message):
        message = '【自动唤醒】' + message
        path = side/f'{event}.json'
        payload = dict(event=event, timestamp=time.time(), message=message, output=str(output))
        with path.open('x', encoding='utf-8') as record:
            # Write the attempt first. An ambiguous CLI timeout must not send twice.
            json.dump(payload, record, ensure_ascii=False)
        try:
            result = subprocess.run([str(args.codex_exe.resolve()), 'queue', '--thread', thread,
                '--resume', '--message', message], cwd=ROOT, capture_output=True,
                encoding='utf-8', errors='replace', timeout=30)
            queued = result.returncode == 0 and 'Queued message' in result.stdout
            resume_requested = queued and 'could not resume thread' not in result.stderr
            payload.update(exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr,
                           queued=queued, resume_requested=resume_requested)
        except (OSError, subprocess.TimeoutExpired) as error:
            payload['error'] = str(error)
        pending = path.with_suffix('.tmp')
        pending.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        pending.replace(path)

    cmd = [sys.executable, '-B', '-X', 'utf8', str(ROOT/'rl/run.py'), 'train_bo3_cards',
           '--mode', 'train', '--serial-tasks', '--max-round', str(args.max_round),
           '--output', str(output), *forwarded[1:]]
    with (side/'learner.stdout.log').open('wb') as stdout, (side/'learner.stderr.log').open('wb') as stderr:
        try:
            process = subprocess.Popen(cmd, cwd=ROOT, stdout=stdout, stderr=stderr)
        except OSError as error:
            wake('failed', f'BO3 训练未能启动。请检查启动器记录 {side}。错误类型 {type(error).__name__}。{RECOVER}')
            raise
        print(f'Learner PID {process.pid}; report {output / "report.json"}', flush=True)
        notified = set()

        def wake_milestones(report):
            for count in ready_milestones(report, args.max_round, notified):
                wake(f'match-{count}', f'BO3 训练已到 {count}/{args.max_round} 场，阶段 checkpoint 已保存。'
                     '请检查 PPO/LfO 权重变化、Critic、状态读写、符卡命中与削血，以及超时对局。'
                     f'报告 {output / "report.json"}。')
                notified.add(count)

        while process.poll() is None:
            wake_milestones(read_report(output))
            time.sleep(2)
        final_report = read_report(output)
        wake_milestones(final_report)
        event, message = exit_event(final_report, args.max_round, process.returncode)
        if event in ('failed', 'memory-pressure') or (event == 'complete' and args.max_round != 100):
            message += f' 报告 {output / "report.json"}。'
        wake(event, message)
        return process.returncode or (1 if event == 'failed' else 0)


if __name__ == '__main__':
    raise SystemExit(main())
