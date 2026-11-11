"""Frozen 98-game review with an eight-native admission limit.

The fixed-seat learner reserves all eight slots until a terminal report. This
also covers startup/reset gaps in process enumeration. Milestone checkpoints
queue unchanged for later review; results never return to training. Each live
evaluator reserves one slot even before its native child appears. Other TH123
processes count against the same limit. Uncoordinated external launches cannot
be prevented by this monitor; it never stops another process.

Use a fresh --output. Creating OUTPUT/STOP stops admission and drains running
evaluators, then writes STOPPED. It does not stop the learner or resume an old
review directory. Importing this module starts no processes.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import psutil

from review_grounded_course import ROOT, STORAGE, ROLES, baseline, matching, read
from analyze_pressure_retention import summary, paired
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.settlement_labels import check_file


MILESTONES = ('200', '400', '600', '800')
TERMINAL = ('PASS_TRAINING', 'BLOCKED', 'STOPPED')
NATIVE_LIMIT = 8
EVALUATOR_LIMIT = 2
EVALUATION_BUDGET = 98
MIN_AVAILABLE = 4 * 1024**3


def pending_jobs(current, known):
    """Only the original 3*4*4 + 5*10 frozen games may enter the queue."""
    milestones = current.get('milestones', {})
    if set(milestones) - set(MILESTONES):
        raise ValueError('Unknown course milestone')
    result = []
    for milestone in MILESTONES:
        if milestone in known or milestone not in milestones:
            continue
        receipt = milestones[milestone]
        if not int(milestone) <= receipt['completed_games'] <= 800:
            raise ValueError('Milestone checkpoint count differs from course')
        check_file(receipt['path'], receipt['sha256'])
        roles = ROLES if milestone == '800' else {k: v for k, v in ROLES.items() if k != 'reimu'}
        result.extend((milestone, receipt, role, character) for role, character in roles.items())
        known.add(milestone)
    return result


def evaluation_command(milestone, receipt, role, character, folder):
    seeds = 5 if milestone == '800' else 2
    command = [sys.executable, '-B', '-X', 'utf8', str(ROOT/'rl/run.py'), 'evaluate_grounded_ppo',
               '--checkpoint', receipt['path'], '--checkpoint-sha', receipt['sha256'],
               '--loader', 'grounded', '--character', str(character), '--seed-count', str(seeds),
               '--capture-context', '--output', str(folder)]
    if role == 'passive':
        command.append('--passive')
    return command, seeds * 2


def native_snapshot():
    """Read process metadata only; incomplete enumeration blocks admission."""
    rows = []
    try:
        for process in psutil.process_iter(['name', 'exe']):
            if process.info['name'] is None:
                return None
            if process.info['name'].lower() == 'th123.exe':
                rows.append(dict(pid=process.pid, exe=process.info['exe']))
    except (psutil.Error, OSError):
        return None
    return rows


def admission(current, children, jobs, native, available):
    """Reserve unseen evaluator children; a visible child consumes that slot."""
    state = dict(allowed=False, native_limit=NATIVE_LIMIT,
                 actual_native=None if native is None else len(native),
                 evaluator_processes=len(children), available_bytes=available)
    if native is None:
        return dict(state, reason='native process enumeration incomplete')
    paths = [str(Path(row['exe']).resolve()).casefold() for row in native if row.get('exe')]
    pending = sum(str((Path(jobs[key]['output'])/'game/th123.exe').resolve()).casefold() not in paths
                  for key in children)
    state.update(pending_native_reservations=pending, occupied_slots=len(native)+pending)
    if current['status'] not in TERMINAL:
        return dict(state, reason='eight fixed learner slots reserved until terminal report')
    if len(children) >= EVALUATOR_LIMIT:
        return dict(state, reason='two evaluator limit')
    if len(native) + pending + 1 > NATIVE_LIMIT:
        return dict(state, reason='eight native limit including pending evaluators')
    if available <= MIN_AVAILABLE:
        return dict(state, reason='requires more than 4GiB available')
    return dict(state, allowed=True, reason='one native slot available')


def finish_job(key, job, sources, report):
    """Keep the existing paired outcome, prediction and final attention audits."""
    folder = Path(job['output'])
    result = read(folder/'report.json')
    if result['status'] != 'PASS_FROZEN_ROSTER':
        raise ValueError('Evaluation did not verify')
    rows = read(folder/'evaluation.json')['games']
    if len(rows) != job['planned_games']:
        raise ValueError('Frozen evaluation game budget differs')
    old = matching(sources[job['role']], rows)
    report['results'][key] = dict(checkpoint_games=job['completed_games'], baseline=summary(old),
        candidate=summary(rows), paired=paired(old, rows), raw=str(folder/'evaluation.json'))
    from audit_grounded_predictions import audit
    audit(Path(job['checkpoint']), [folder/'evaluation-context'], folder/'prediction-quality.json')
    from analyze_pressure_retention import native_analysis, conditional_comparison
    atomic_json(folder/'native-behavior.json', native_analysis(folder/'evaluation-context'))
    if key.startswith('800-'):
        from types import SimpleNamespace
        from audit_danger_attention import audit as audit_attention
        conditional_comparison(folder/'evaluation-context',
            Path('P:/SokuRL/models/PPO5000_261110/model.zip'), Path(job['checkpoint']),
            folder/'same-history-choices.json', new_loader='grounded')
        audit_attention(SimpleNamespace(checkpoint=Path(job['checkpoint']), loader='grounded',
            context=[folder/'evaluation-context'], output=folder/'danger-attention'))
    job['status'] = 'PASS'


def review(args):
    run, out = args.run.resolve(), args.output.resolve()
    if out.exists() or not out.is_relative_to(STORAGE.resolve()):
        raise ValueError('Fresh P output required')
    initial = read(run/'report.json')
    if initial.get('parent_games') != 5000 or initial.get('course_target') != 800:
        raise ValueError('Only approved5000+800 course')
    owner = None
    if initial['status'] not in TERMINAL:
        owner = psutil.Process(initial['pid'])
        if (owner.create_time() != initial['process_created'] or
                str(run).lower().replace('\\', '/') not in ' '.join(owner.cmdline()).lower().replace('\\', '/')):
            raise ValueError('Training owner identity mismatch')
    sources = {role: baseline(role) for role in ROLES}
    out.mkdir(parents=True)
    report = dict(status='MONITORING', pid=os.getpid(), created=psutil.Process().create_time(),
        run=str(run), started=time.time(), training_budget=800, evaluation_budget=EVALUATION_BUDGET,
        scheduled_games=0, jobs={}, results={}, failures=[],
        notes=['Eight learner slots reserved until training terminates; milestones may be evaluated later.',
               'At most two evaluators; actual TH123 processes plus pending children may not exceed eight.',
               'One exploratory arm; opponent mix and auxiliary loss effects cannot be separated.',
               'Intermediate probes are directional; final Reimu is held out. No evaluation trains or selects weights.'])
    children, handles, known, queue = {}, {}, set(), []
    deadline = time.time() + 48*3600
    stopping = False
    try:
        while time.time() < deadline:
            current = read(run/'report.json')
            report.update(training_status=current['status'], training_completed=len(current['training_games']))
            terminal = current['status'] in TERMINAL
            if not terminal and (owner is None or not owner.is_running() or owner.create_time() != initial['process_created']):
                raise RuntimeError('Training owner exited without terminal receipt; no automatic restart')
            stopping = stopping or (out/'STOP').exists()
            if not stopping:
                queue.extend(pending_jobs(current, known))
            for key, child in list(children.items()):
                code = child.poll()
                if code is None:
                    continue
                for stream in handles.pop(key):
                    stream.close()
                children.pop(key)
                job = report['jobs'][key]
                if code:
                    report['failures'].append(dict(job=key, returncode=code))
                    job['status'] = 'FAILED'
                else:
                    finish_job(key, job, sources, report)
            while queue and not stopping:
                # Re-read on every admission, including a second immediate spawn.
                current = read(run/'report.json')
                stopping = (out/'STOP').exists()
                capacity = admission(current, children, report['jobs'], native_snapshot(),
                                     psutil.virtual_memory().available)
                report['admission'] = capacity
                if stopping or not capacity['allowed']:
                    break
                milestone, receipt, role, character = queue[0]
                key = f'{milestone}-{role}'
                folder = out/key
                command, planned = evaluation_command(milestone, receipt, role, character, folder)
                if report['scheduled_games'] + planned > EVALUATION_BUDGET:
                    raise RuntimeError('Frozen evaluation budget exceeded')
                check_file(receipt['path'], receipt['sha256'])
                streams = (open(out/f'{key}.stdout.log', 'w'), open(out/f'{key}.stderr.log', 'w'))
                try:
                    child = subprocess.Popen(command, cwd=ROOT, stdout=streams[0], stderr=streams[1],
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
                except BaseException:
                    for stream in streams:
                        stream.close()
                    raise
                children[key], handles[key] = child, streams
                queue.pop(0)
                report['scheduled_games'] += planned
                report['jobs'][key] = dict(status='RUNNING', pid=child.pid, output=str(folder), role=role,
                    checkpoint=receipt['path'], checkpoint_sha256=receipt['sha256'],
                    completed_games=receipt['completed_games'], planned_games=planned, command=command)
                atomic_json(out/'report.json', report)
            report['queued_jobs'] = len(queue)
            if stopping:
                report['status'] = 'DRAINING' if children else 'STOPPED'
                if not children:
                    break
            elif terminal and not queue and not children:
                complete = (current['status'] == 'PASS_TRAINING' and len(current['training_games']) == 800
                            and known == set(MILESTONES) and report['scheduled_games'] == EVALUATION_BUDGET
                            and not report['failures'])
                report['status'] = 'COMPLETE' if complete else 'INCOMPLETE'
                break
            atomic_json(out/'report.json', report)
            time.sleep(15)
        else:
            raise TimeoutError('Bounded48h review deadline reached')
    except BaseException:
        report.update(status='BLOCKED', error=traceback.format_exc())
        raise
    finally:
        report['still_running_evaluators'] = [dict(key=k, pid=p.pid) for k, p in children.items() if p.poll() is None]
        for streams in handles.values():
            for stream in streams:
                stream.close()
        report['updated'] = time.time()
        atomic_json(out/'report.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    review(parser.parse_args())
