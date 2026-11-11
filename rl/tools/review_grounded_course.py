"""Bounded frozen reviews of one running800-game course; never trains/restarts it."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import psutil

from analyze_pressure_retention import summary, paired
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.settlement_labels import check_file

ROOT=Path(__file__).resolve().parents[2]
STORAGE=Path('P:/SokuRL/runs')
PARENT_SHA='5b0448620180c808a4013a0c574148be9bc61d47cabdde1e87f90ceb780435a2'
BASELINES={
    'marisa': [STORAGE/f'ppo5000-frozen40-20261110-r2/god-{i}/evaluation.json' for i in range(2)],
    'passive': [STORAGE/f'ppo5000-frozen40-20261110-r2/passive-{i}/evaluation.json' for i in range(2)],
    'youmu': [STORAGE/'pressure-next-stage-20261111/baseline-youmu20/evaluation.json'],
    'cirno': [STORAGE/'pressure-next-stage-20261111/baseline-cirno20/evaluation.json'],
    'reimu': [STORAGE/f'ppo5000-vsreimu10-20261110/reimu-{i}/evaluation.json' for i in range(2)],
}
ROLES={'marisa':1,'youmu':5,'cirno':16,'passive':1,'reimu':0}


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def baseline(role):
    rows=[]
    for path in BASELINES[role]:
        receipt=read(path.parent/'report.json')
        # Existing manifests use explicit checkpoint hash rather than a label.
        hashes={receipt.get(k) for k in ('checkpoint_sha256','source_checkpoint_sha256','checkpoint_sha')}
        if PARENT_SHA not in hashes:
            raise ValueError('Baseline model identity unverified: '+str(path))
        rows.extend(read(path)['games'])
    return rows


def matching(old,new):
    keys={(r['world_seed'],r['opponent_seed'],r['seat']) for r in new}
    selected=[r for r in old if (r['world_seed'],r['opponent_seed'],r['seat']) in keys]
    if len(selected)!=len(new):raise ValueError('Frozen world/opponent/seat pairing incomplete')
    return selected


def review(args):
    run=args.run.resolve();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(STORAGE.resolve()):raise ValueError('Fresh P output required')
    initial=read(run/'report.json')
    if initial.get('parent_games')!=5000 or initial.get('course_target')!=800:
        raise ValueError('Only approved5000+800 course')
    owner=psutil.Process(initial['pid'])
    if owner.create_time()!=initial['process_created'] or str(run).lower().replace('\\','/') not in ' '.join(owner.cmdline()).lower().replace('\\','/'):
        raise ValueError('Training owner identity mismatch')
    sources={role:baseline(role) for role in ROLES}
    out.mkdir(parents=True)
    report=dict(status='MONITORING',pid=os.getpid(),created=psutil.Process().create_time(),run=str(run),
                started=time.time(),training_budget=800,evaluation_budget=98,jobs={},results={},failures=[],
                notes=['One exploratory training arm; cannot isolate auxiliary loss from changed opponent mix.',
                       'Intermediate four-game-per-role probes are direction checks, not statistical proof.',
                       'Final ten-game-per-role evaluation is frozen and never used for updates or weight selection.',
                       'Reimu is excluded from this course training; retained as a held-out opponent.'])
    children={};handles={};known=set();queue=[];deadline=time.time()+48*3600
    try:
        while time.time()<deadline:
            current=read(run/'report.json');report['training_status']=current['status']
            report['training_completed']=len(current['training_games'])
            for milestone,receipt in current.get('milestones',{}).items():
                if milestone in known:continue
                check_file(receipt['path'],receipt['sha256'])
                roles=ROLES if milestone=='800' else {k:v for k,v in ROLES.items() if k!='reimu'}
                for role,character in roles.items():queue.append((milestone,receipt,role,character))
                known.add(milestone)
            for key,child in list(children.items()):
                code=child.poll()
                if code is None:continue
                for stream in handles.pop(key):stream.close()
                children.pop(key)
                job=report['jobs'][key]; folder=Path(job['output'])
                if code:
                    report['failures'].append(dict(job=key,returncode=code));job['status']='FAILED';continue
                result=read(folder/'report.json')
                if result['status']!='PASS_FROZEN_ROSTER':raise ValueError('Evaluation did not verify')
                rows=read(folder/'evaluation.json')['games'];old=matching(sources[job['role']],rows)
                report['results'][key]=dict(checkpoint_games=job['completed_games'],baseline=summary(old),
                    candidate=summary(rows),paired=paired(old,rows),raw=str(folder/'evaluation.json'))
                # Full causal histories are evaluated only; never return to training.
                from audit_grounded_predictions import audit
                audit(Path(job['checkpoint']),[folder/'evaluation-context'],folder/'prediction-quality.json')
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
                job['status']='PASS'
            # At most two extra private frozen games beside the four learners.
            while queue and len(children)<2 and psutil.virtual_memory().available>4*1024**3:
                milestone,receipt,role,character=queue.pop(0);key=f'{milestone}-{role}'
                folder=out/key
                command=[sys.executable,'-B','-X','utf8',str(ROOT/'rl/run.py'),'evaluate_grounded_ppo',
                    '--checkpoint',receipt['path'],'--checkpoint-sha',receipt['sha256'],'--loader','grounded',
                    '--character',str(character),'--seed-count','5' if milestone=='800' else '2',
                    '--capture-context','--output',str(folder)]
                if role=='passive':command.append('--passive')
                streams=(open(out/f'{key}.stdout.log','w'),open(out/f'{key}.stderr.log','w'))
                child=subprocess.Popen(command,cwd=ROOT,stdout=streams[0],stderr=streams[1],
                                       creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                children[key]=child;handles[key]=streams
                report['jobs'][key]=dict(status='RUNNING',pid=child.pid,output=str(folder),role=role,
                    checkpoint=receipt['path'],checkpoint_sha256=receipt['sha256'],
                    completed_games=receipt['completed_games'],command=command)
            terminal=current['status'] in ('PASS_TRAINING','BLOCKED')
            if not terminal:
                if not owner.is_running() or owner.create_time()!=initial['process_created']:
                    raise RuntimeError('Training owner exited without terminal receipt; no automatic restart')
            if terminal and not queue and not children:
                if current['status']=='PASS_TRAINING' and len(current['training_games'])!=800:
                    raise ValueError('Course completed count differs from800')
                report['status']='COMPLETE' if current['status']=='PASS_TRAINING' and not report['failures'] else 'INCOMPLETE'
                break
            atomic_json(out/'report.json',report)
            time.sleep(15)
        else:raise TimeoutError('Bounded48h review deadline reached')
    except BaseException:
        report.update(status='BLOCKED',error=traceback.format_exc());raise
    finally:
        # Do not kill the learner or detached native jobs on review failure.
        report['still_running_evaluators']=[dict(key=k,pid=p.pid) for k,p in children.items() if p.poll() is None]
        report['updated']=time.time();atomic_json(out/'report.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    review(parser.parse_args())
