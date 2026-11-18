"""Run the two Youmu PPO arms and unguided evaluations strictly in sequence."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

from evaluate_target_card_bo3 import ROOT, read, sha256
from soku_rl.rl.source_stream import atomic_json


def read_cleanup(path, timeout=120):
    """The independent cleanup owner may finish after the training process."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            return read(path)
        except (FileNotFoundError, PermissionError, json.JSONDecodeError):
            if time.monotonic() >= deadline:
                raise
            time.sleep(min(.25, max(0, deadline - time.monotonic())))


def validate(output, count):
    report = read(output / 'report.json')
    if (report['status'] != 'COMPLETE' or len(report['games']) != count
            or not report['native_closed'] or not report['bridge_verified']):
        raise RuntimeError(f'Incomplete or unclean stage: {output}')
    checkpoint = report['checkpoint']
    if sha256(checkpoint['path']) != checkpoint['sha256']:
        raise RuntimeError('Checkpoint receipt changed')
    saved = read(Path(checkpoint['path']))
    for key in ('model', 'rng'):
        if sha256(saved[key]) != saved[key + '_sha256']:
            raise RuntimeError(f'Changed {key}')
    cleanup = read_cleanup(output / 'game/private-archive-cleanup.json')
    if (cleanup['status'] != 'REMOVED_PRIVATE_ARCHIVES' or cleanup['source_game_modified']
            or any((output / 'game' / p).exists() for p in cleanup['removed'])):
        raise RuntimeError('Private runtime cleanup failed')
    keys = [(g['lane_id'],g['context']['match_ordinal']) for g in report['games']]
    if len(set(keys)) != count or any(g['role'] != 'YoumuGod' for g in report['games']):
        raise RuntimeError('Duplicate games or wrong opponent')
    return report


def seed_keys(report):
    return sorted((g['learner_seat'],g['context']['world_seed'],g['context']['opponent_seed'])
                  for g in report['games'])


def run(args):
    out, wake = args.output.resolve(), args.wake.resolve()
    out.mkdir(exist_ok=True)
    status = dict(status='RUNNING', phases={}, order=['control','guided','control-eval','guided-eval'],
                  matches_per_arm=200, eval_matches_per_arm=40, concurrent_arms=1)
    path = out / 'trial.json'
    # Complete native gate before admitting either formal arm.
    validate(out / 'pilot-guided', 4)
    manifest = read(args.manifest)
    for filename,digest in manifest['gates'].items():
        if sha256(filename) != digest or read(Path(filename))['status'] != 'PASS':
            raise RuntimeError(f'Engineering gate changed or failed: {filename}')
    try:
        for name in status['order']:
            if (out / 'STOP').exists():
                status['status'] = 'STOPPED'
                return
            for filename, digest in manifest['sources'].items():
                if sha256(ROOT / filename) != digest:
                    raise RuntimeError(f'Pinned source changed: {filename}')
            evaluation = name.endswith('-eval')
            guided = name == 'guided'
            count = 40 if evaluation else 200
            folder = out / name
            initial = (Path(status['phases'][name.removesuffix('-eval')]['checkpoint']['path'])
                       if evaluation else args.initial)
            command = [sys.executable,'-B','rl/run.py','train_target_card_bo3',str(args.named_model),
                       str(args.bridge),str(folder),'--bridge-sha',args.bridge_sha,
                       '--initial-checkpoint',str(initial),'--single-role','YoumuGod','--matches',str(count),
                       '--seed',str(2026111881 if evaluation else 2026111811),'--safety-frames','100000',
                       '--gradient-audit','--capture-first-rollout','--card-credit-audit']
            if guided:
                command += ['--oge-artifact',str(args.artifact)]
            if evaluation:
                command += ['--frozen']
            complete = False
            if folder.exists():
                prior = read(folder / 'report.json')
                complete = prior['status'] == 'COMPLETE'
                if not complete:
                    if not args.resume or prior['status'] != 'FAILED' or not prior['native_closed']:
                        raise RuntimeError(f'Refusing automatic restart of {name}: {prior["status"]}')
                    command += ['--resume']
            if not complete:
                if any(p.name().lower() == 'th123.exe' for p in psutil.process_iter()):
                    raise RuntimeError('Native game resources are occupied')
                task_name = f'oge-{name}-{time.time_ns()}'
                supervised = [sys.executable,'-B','rl/run.py','bo3_plan_wake','--root',str(wake),
                              'task','--ledger',str(folder/'report.json'),task_name,'--',*command]
                with (out / f'{task_name}.log').open('wb') as log:
                    child = subprocess.Popen(supervised,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                    status.update(active=name,child=dict(pid=child.pid,created=psutil.Process(child.pid).create_time()),
                                  command=command)
                    atomic_json(path,status)
                    code = child.wait()
                if code:
                    raise RuntimeError(f'{name} exited {code}; inspect {wake / task_name}')
            report = validate(folder,count)
            if evaluation:
                origin = read(initial)
                saved = read(Path(report['checkpoint']['path']))
                if saved['updates'] != origin['updates']:
                    raise RuntimeError('Frozen evaluation updated the optimizer')
                import torch
                from soku_rl.rl.target_card_ppo import TargetCardPPO
                before = TargetCardPPO.load(origin['model'],device='cpu')
                after = TargetCardPPO.load(saved['model'],device='cpu')
                old = dict(before.policy.named_parameters())
                if any(not torch.equal(old[key],value) for key,value in after.policy.named_parameters()):
                    raise RuntimeError('Frozen evaluation changed parameters')
                del before,after
            status['phases'][name] = dict(checkpoint=report['checkpoint'],summary=report['phase_summary'],
                                          report=str(folder/'report.json'))
            atomic_json(path,status)
        for suffix in ('','-eval'):
            if seed_keys(read(out/f'control{suffix}/report.json')) != seed_keys(read(out/f'guided{suffix}/report.json')):
                raise RuntimeError('The two arms used different native seeds/seats')
        status['status'] = 'COMPLETE'
    except BaseException as error:
        status.update(status='FAILED',error=f'{type(error).__name__}: {error}')
        raise
    finally:
        atomic_json(path,status)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('output','wake','initial','named_model','bridge','artifact','manifest'):
        p.add_argument('--'+name.replace('_','-'),type=Path,required=True)
    p.add_argument('--bridge-sha',required=True)
    p.add_argument('--resume',action='store_true')
    run(p.parse_args())


if __name__ == '__main__':
    main()
