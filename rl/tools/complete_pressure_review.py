"""Bounded dependency job: evaluate completed pressure arms without retraining.

This is a continuation of one experiment, not a recurring automation. Any failed
training/evaluation child ends the job; it never restarts or substitutes a model.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import psutil
from analyze_pressure_retention import summary, paired, native_analysis, conditional_comparison
from summarize_pressure_transfer import analyze as pressure_analysis

ROOT=Path(__file__).resolve().parents[2]
PROTECTED=Path('P:/SokuRL/models/PPO5000_261110/model.zip')
EXPECTED='5b0448620180c808a4013a0c574148be9bc61d47cabdde1e87f90ceb780435a2'


def read(path): return json.loads(path.read_text(encoding='utf8'))
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main(args):
    out=args.output.resolve()
    if out.exists() or not out.is_relative_to(Path('P:/SokuRL/runs').resolve()):
        raise ValueError('Fresh P output required')
    out.mkdir(parents=True)
    report=dict(status='WAITING_FOR_APPROVED_COURSE',pid=os.getpid(),created=psutil.Process().create_time(),
                started=time.time(),training_games_added=0,children=[],results={})
    def save(): (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    save()
    controller=args.course/'controller.json'; initial=read(controller)
    arms={arm:args.course/f'{arm}-main' for arm in ('A','B')}
    if args.recovered_b: arms['B']=args.recovered_b
    report['authoritative_arms']={arm:str(path) for arm,path in arms.items()}
    driver=ROOT/'rl/tools/evaluate_pressure_roster.py'; driver_sha=digest(driver)
    try:
        deadline=time.monotonic()+24*3600
        while True:
            if args.recovered_b:
                states={arm:read(path/'report.json') for arm,path in arms.items()}
                if any(value['status']=='BLOCKED' for value in states.values()):
                    raise RuntimeError('Authoritative recovered course failed; no automatic retry')
                if all(value['status']=='PASS' for value in states.values()):
                    stage=dict(actual_completed=sum(value['total_training_games'] for value in states.values()),
                               comparison={arm:value['evaluation_summary'] for arm,value in states.items()})
                    break
                for value in states.values():
                    if value['status']=='PASS': continue
                    owner=psutil.Process(value['pid'])
                    if abs(owner.create_time()-value['process_created'])>.1:
                        raise RuntimeError('Authoritative trainer identity changed')
                if time.monotonic()>deadline: raise TimeoutError('24h dependency bound reached')
                time.sleep(30)
                continue
            stage=read(controller)
            if stage['status']=='COMPLETE': break
            if stage['status']=='BLOCKED': raise RuntimeError('Approved pressure controller failed')
            owner=psutil.Process(initial['pid'])
            if abs(owner.create_time()-initial['process_created'])>.1:
                raise RuntimeError('Training owner identity changed')
            if time.monotonic()>deadline: raise TimeoutError('24h dependency bound reached')
            time.sleep(30)
        if stage['actual_completed']!=500 or digest(PROTECTED)!=EXPECTED:
            raise RuntimeError('Training ledger or protected checkpoint differs')
        for arm in ('A','B'):
            completed=read(arms[arm]/'report.json')
            if completed['status']!='PASS' or completed['total_training_games']!=250:
                raise RuntimeError('No verified completed course')
            if digest(arms[arm]/'final.zip')!=completed['final_sha256']:
                raise RuntimeError('Completed checkpoint hash differs')
        # Native pressure transfer checks finish inside the parent before this job.
        # Wait for bounded spare capacity; do not terminate other jobs or applications.
        deadline=time.monotonic()+6*3600
        while sum(p.info['name']=='th123.exe' for p in psutil.process_iter(['name']))>6 or psutil.virtual_memory().available<4*2**30:
            if time.monotonic()>deadline: raise TimeoutError('6h native-resource wait bound reached')
            time.sleep(30)
        report['status']='FROZEN_RETENTION_EVALUATION';save()
        for character,name in [(1,'marisa'),(5,'youmu'),(16,'cirno')]:
            children=[]
            if digest(driver)!=driver_sha: raise RuntimeError('Pinned evaluation driver changed')
            for arm in ('A','B'):
                target=out/f'{arm}-{name}'
                command=[sys.executable,'-B','-X','utf8',str(ROOT/'rl/run.py'),'evaluate_pressure_roster',
                         '--character',str(character),'--output',str(target),'--capture-context',
                         '--completed-pressure-run',str(arms[arm])]
                with (out/f'{arm}-{name}.stdout.log').open('wb') as stdout,(out/f'{arm}-{name}.stderr.log').open('wb') as stderr:
                    child=subprocess.Popen(command,cwd=ROOT,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
                children.append(child)
                report['children'].append(dict(pid=child.pid,created=psutil.Process(child.pid).create_time(),command=command));save()
            codes=[p.wait(timeout=3*3600) for p in children]
            if any(codes): raise RuntimeError(f'Frozen evaluation failure: {name}, {codes}')
            if name=='marisa':
                baseline=[]
                for part in ('god-0','god-1'):
                    baseline+=read(Path('P:/SokuRL/runs/ppo5000-frozen40-20261110-r2')/part/'evaluation.json')['games']
            else:
                baseline=read(args.baseline/f'baseline-{name}20/evaluation.json')['games']
            report['results'][name]=dict(before=summary(baseline))
            for arm in ('A','B'):
                target=out/f'{arm}-{name}'
                receipt=read(target/'report.json')
                if receipt['status']!='PASS_FROZEN_ROSTER' or receipt['completed_games']!=20:
                    raise RuntimeError('Incomplete frozen evaluation')
                rows=read(target/'evaluation.json')['games']
                analysis=native_analysis(target/'evaluation-context')
                (target/'native-analysis.json').write_text(json.dumps(analysis,indent=2))
                conditional_comparison(target/'evaluation-context',PROTECTED,arms[arm]/'final.zip',target/'conditional.json')
                (target/'pressure-transfer.json').write_text(json.dumps(pressure_analysis(target/'evaluation-context'),indent=2))
                report['results'][name][arm]=dict(after=summary(rows),paired=paired(baseline,rows),
                    checkpoint=receipt['checkpoint'],checkpoint_sha256=receipt['checkpoint_sha256'])
                save()
        report.update(status='COMPLETE_FROZEN_RETENTION_REPORT',finished=time.time(),
                      evaluation_games_added=120,course_comparison=stage['comparison'],
                      limitation='Completion is not proof of learning or universal pressure transfer. Interpret crush/KO and retention jointly.')
    except BaseException:
        report.update(status='BLOCKED',finished=time.time(),error=traceback.format_exc())
        raise
    finally: save()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--course',type=Path,required=True)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--recovered-b',type=Path)
    main(parser.parse_args())
