"""Bounded parallel native feature preparation; no training or silent retries."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from soku_rl.rl.event_feature_store import SCHEMA, game_episodes
from soku_rl.rl.settlement_labels import read_json,sha256
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.feature_progress import read_progress, write_progress
from runtime_storage import native_output_allowed

ROOT = Path(__file__).resolve().parents[2]


def memory_requirement(workers, worker_memory_mib, reserve_memory_mib):
    if not 1 <= workers <= 8:
        raise ValueError('1..8 workers required')
    if worker_memory_mib < 1280 or reserve_memory_mib < 1024:
        raise ValueError('At least1280MiB per worker and1024MiB system reserve required')
    return (workers * worker_memory_mib + reserve_memory_mib) * 1024**2


def worker_status(process, job):
    directory = Path(job['output'])
    result = dict(pid=process.pid,exit_code=process.poll(),output=str(directory),
                  completed_games=None,live=None,telemetry_errors=[])
    for name in ('progress', 'live'):
        try:
            value = read_progress(directory/(name+'.json'))
            if value is not None and not isinstance(value,dict):
                raise ValueError('Telemetry object required')
            if name == 'progress':
                if value is not None and not isinstance(value.get('cases'),list):
                    raise ValueError('Telemetry cases list required')
                result['completed_games'] = 0 if value is None else len(value['cases'])
            else:
                result['live'] = value
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            result['telemetry_errors'].append(dict(path=str(directory/(name+'.json')),error=repr(error)))
    return result


def monitor_workers(out, processes, jobs, status, *, reserve_memory_mib, started, poll_seconds=5):
    import psutil
    while True:
        states = [worker_status(process,job) for process,job in zip(processes,jobs)]
        failed = [state for state in states if state['exit_code'] not in (None,0)]
        available = psutil.virtual_memory().available
        counts = [state['completed_games'] for state in states]
        status.update(status='RUNNING_WITH_WORKER_FAILURES' if failed else 'RUNNING',
            jobs=states,seconds=time.perf_counter()-started,available_memory_bytes=available,
            low_memory_warning=available < reserve_memory_mib*1024**2,
            completed_games=sum(counts) if all(n is not None for n in counts) else None,
            worker_failure_count=len(failed),
            telemetry_error_count=sum(len(s['telemetry_errors']) for s in states))
        try:
            write_progress(out/'status.json',status)
        except (OSError, RuntimeError) as error:
            status['status_publish_error'] = repr(error)
            print(f'STATUS_PUBLISH_ERROR {error!r}; workers continue independently',file=sys.stderr,flush=True)
        if all(state['exit_code'] is not None for state in states):
            return
        time.sleep(poll_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--game-template',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--worker-memory-mib',type=int,default=1800,
        help='Explicit per-worker admission budget;1280MiB minimum, not a process memory limit')
    parser.add_argument('--reserve-memory-mib',type=int,default=1024,
        help='Admission safety reserve; low live RAM is reported, not a global worker stop')
    parser.add_argument('--numbers',type=int,nargs='+',help='Explicit pilot subset; default all games')
    parser.add_argument('--resume',action='store_true',help='Explicit restart from accepted per-game receipts, no retry loop')
    parser.add_argument('--reset-mode',choices=('full-scene','reuse'),default='full-scene')
    parser.add_argument('--reuse-from',type=Path,nargs='*',default=[])
    args = parser.parse_args()
    out = args.output.resolve()
    if not native_output_allowed(out) or out.exists() != args.resume:
        raise ValueError('New project-local output or explicit --resume required')
    required_memory = memory_requirement(args.workers,args.worker_memory_mib,args.reserve_memory_mib)
    import psutil
    if any((p.info['name'] or '').lower()=='th123.exe' for p in psutil.process_iter(['name'])):
        raise RuntimeError('Existing game process; no campaign deployment')
    available_memory = psutil.virtual_memory().available
    if available_memory < required_memory:
        raise RuntimeError('Insufficient measured available RAM for requested workers')
    dataset = read_json(args.dataset)
    entries = dataset['games']
    if args.numbers is not None:
        numbers = set(args.numbers)
        entries = [e for e in entries if e['number'] in numbers]
        if {e['number'] for e in entries} != numbers:
            raise ValueError('Missing pilot games')
    if len(entries) < args.workers:
        raise ValueError('At least one source game per worker')
    bins = [[] for _ in range(args.workers)]
    frames = [0] * args.workers
    for entry in sorted(entries,key=lambda e:e['game']['frames'],reverse=True):
        index = min(range(args.workers),key=lambda i:frames[i])
        bins[index].append(entry['number']);frames[index]+=entry['game']['frames']
    out.mkdir(parents=True,exist_ok=args.resume)
    jobs=[]
    for i, numbers in enumerate(bins):
        destination = out/f'worker-{i}'
        command=[sys.executable,'-B',str(ROOT/'rl/run.py'),'prepare_event_features',
            '--dataset',str(args.dataset.resolve()),'--config',str(args.config.resolve()),
            '--game-template',str(args.game_template.resolve()),'--output',str(destination),
            '--numbers',*map(str,sorted(numbers)),'--campaign-root',str(out),
            '--reset-mode',args.reset_mode,'--reuse-from',*[str(p.resolve()) for p in args.reuse_from]]
        jobs.append(dict(output=str(destination),command=command,frames=frames[i],games=len(numbers)))
    request=dict(dataset=str(args.dataset.resolve()),dataset_sha256=sha256(args.dataset),
        jobs=jobs,workers=args.workers,native_frames=sum(frames),source_games=len(entries),training=False,
        memory_admission=dict(worker_memory_mib=args.worker_memory_mib,
            reserve_memory_mib=args.reserve_memory_mib,required_bytes=required_memory,
            available_bytes_at_launch=available_memory),
        failure_policy='Isolate failed workers; other workers continue. Telemetry errors visible, not game failures. No automatic global STOP, fallback or game retry.')
    if args.resume:
        previous = read_json(out/'campaign.json')
        if previous.get('memory_admission'):
            request['memory_admission']['available_bytes_at_launch'] = previous['memory_admission']['available_bytes_at_launch']
        if previous!=request:
            raise ValueError('Explicit resume request changed')
        if (out/'STOP').exists():
            raise ValueError('Preserved STOP marker requires failure review before any resume')
        for job in jobs:
            if Path(job['output']).exists():
                job['command']=job['command']+['--resume']
    else:
        atomic_json(out/'campaign.json',request)
    processes, handles=[],[]
    started=time.perf_counter()
    status=dict(status='RUNNING',pid=os.getpid(),workers=args.workers,source_games=len(entries),jobs=[])
    try:
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
                 TEMP=str(out),TMP=str(out))
        for i,job in enumerate(jobs):
            try:
                stdout=(out/f'worker-{i}.stdout.log').open('xb')
                handles.append(stdout)
                stderr=(out/f'worker-{i}.stderr.log').open('xb')
                handles.append(stderr)
                process=subprocess.Popen(job['command'],cwd=ROOT,env=env,stdout=stdout,stderr=stderr)
            except OSError as error:
                status.setdefault('launch_errors',[]).append(dict(output=job['output'],error=repr(error)))
                process=SimpleNamespace(pid=None,returncode=127,poll=lambda:127)
            processes.append(process)
            status['jobs'].append(dict(pid=process.pid,output=job['output'],games=job['games']))
        monitor_workers(out,processes,jobs,status,reserve_memory_mib=args.reserve_memory_mib,started=started)
        cases=[]
        byid={e['game_id']:e for e in entries}
        counts={}
        failures=[]
        for process,job in zip(processes,jobs):
            directory=Path(job['output'])
            try:
                report=read_json(directory/'report.json')
                if report['schema']!=SCHEMA or report['status'] not in ('PASS_NATIVE_FEATURE_EXPORT','BLOCKED') or not report['private_dll_restored']:
                    raise RuntimeError('Worker report identity or DLL restoration failed')
            except (OSError, ValueError, KeyError, RuntimeError) as error:
                failures.append(dict(output=str(directory),exit_code=process.returncode,error=repr(error)))
                continue
            if process.returncode != 0 or report['status']!='PASS_NATIVE_FEATURE_EXPORT':
                failures.append(dict(output=str(directory),exit_code=process.returncode,error=report.get('error')))
            for case in report['cases']:
                for episode in game_episodes(directory,case,args.dataset.resolve().parent,byid[case['game_id']]):
                    for group, valid in zip(episode['groups'],episode['valid']):
                        if valid:
                            key=episode['split']+':'+group
                            counts[key]=counts.get(key,0)+1
                combined=dict(case,shard=str((directory/case['shard']).relative_to(out)))
                cases.append(combined)
        covered={c['game_id'] for c in cases}
        if len(cases)!=len(covered) or not covered <= set(byid):
            raise RuntimeError('Campaign game coverage mismatch')
        complete=not failures and covered==set(byid)
        status.update(status='PASS_NATIVE_FEATURE_EXPORT' if complete else 'BLOCKED',schema=SCHEMA,cases=cases,
            dataset=str(args.dataset.resolve()),dataset_sha256=sha256(args.dataset),counts=counts,
            worker_failures=failures,missing_games=sorted(set(byid)-covered),
            native_frames=sum(c['frames'] for c in cases),valid_labels=sum(c['valid_labels'] for c in cases),
            seconds=time.perf_counter()-started,training=False,completed_games=len(cases),
            jobs=[dict(pid=p.pid,exit_code=p.returncode,output=j['output'],games=j['games']) for p,j in zip(processes,jobs)])
        atomic_json(out/'report.json',status)
    except BaseException as error:
        status.update(status='BLOCKED',error=repr(error),seconds=time.perf_counter()-started,
            workers_continue_independently=[dict(pid=p.pid,output=j['output'])
                for p,j in zip(processes,jobs) if p.poll() is None])
        atomic_json(out/'report.json',status)
        raise
    finally:
        for handle in handles:
            handle.close()
        write_progress(out/'status.json',status)
    print(json.dumps({k:v for k,v in status.items() if k not in ('cases','jobs')},indent=2),flush=True)
    if status['status']!='PASS_NATIVE_FEATURE_EXPORT':
        raise SystemExit(1)


if __name__=='__main__':
    main()
