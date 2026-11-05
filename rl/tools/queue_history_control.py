"""Serial bounded matched experiment; no retries, budget expansion or fallback."""
from pathlib import Path
import argparse,json,time,subprocess,sys,datetime,hashlib,os
import numpy as np
import psutil
from soku_rl.rl.source_stream import atomic_json
ROOT=Path(__file__).resolve().parents[2]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def summarize(base,report):
    old=read(base/'history-trajectory/report.json')['trajectory'];new=report['control_trajectory'];comparison={}
    for name,curve in [('with_position_history',old),('without_position_history',new)]:
        initial=curve['0']['evaluation']['mean_damage'];rows=[]
        for key in ('0','25','50','75','100'):
            v=curve[key];e=v['evaluation'];games=e['games']
            rows.append(dict(milestone=int(key),actual_training_games=v['actual_training_games'],
                transitions=v['transitions'],ppo_epochs=v['ppo_updates'],damage=e['mean_damage'],
                change_from_zero=e['mean_damage']-initial,ratio_to_zero=e['mean_damage']/initial if initial else None,
                hits=float(np.mean([g['reward_parts']['hits'] for g in games])),
                survival_frames=float(np.mean([g['frame'] for g in games])),wins=e['wins'],
                per_game_damage=[g['reward_parts']['damage_dealt'] for g in games]))
        comparison[name]=rows
    result=dict(status='PASS_MATCHED_HISTORY_CONTROL',curves=comparison,
        caveats=['Shared learned BC tensors identical; only explicit position branch removed, LSTM remains in both.',
            '100 games per group; actual transitions and PPO epochs may differ and are reported at every checkpoint.',
            'Same five deterministic native cases /three world seeds; small developmental evaluation, not sealed test.',
            'This tests drift over0..100, not permanent resistance beyond the observed budget.'])
    atomic_json(base/'comparison.json',result)
    lines=['Matched history/no-history fixedC+narrowStun experiment','',
        'Group | requested node | actual games | transitions | PPOepochs | damage | delta from own0 | hits | survivalF | wins/5']
    for name,rows in comparison.items():
        for v in rows:lines.append(f"{name} | {v['milestone']} | {v['actual_training_games']} | {v['transitions']} | {v['ppo_epochs']} | {v['damage']:.1f} | {v['change_from_zero']:+.1f} | {v['hits']:.2f} | {v['survival_frames']:.1f} | {v['wins']}")
    lines+=['',*result['caveats']]
    (base/'comparison.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def run(base):
    base=base.resolve()
    if not base.is_relative_to(ROOT/'rl/runs') or not base.exists():raise ValueError('Existing project-local launch folder required')
    if (base/'control').exists() or (base/'queue.json').exists():raise ValueError('Refusing duplicate queue/control')
    launch=read(base/'history-launch.json');expected=datetime.datetime.fromisoformat(launch['created_utc'].replace('Z','+00:00')).timestamp()
    pins={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'rl/tools/train_position_combined.py',ROOT/'rl/src/soku_rl/rl/no_position_control.py',ROOT/'rl/src/soku_rl/rl/position_reference_ppo.py',ROOT/'rl/src/soku_rl/rl/response_window_ppo.py',ROOT/'rl/config/no_position_combined_ppo.yaml',ROOT/'rl/config/ppo_reference.yaml',Path(__file__)]}
    state=dict(status='WAITING_HISTORY_EVALUATION',pid=os.getpid(),started=time.time(),pins=pins,training_target=100,history_launch=launch)
    atomic_json(base/'queue.json',state)
    try:
        deadline=time.monotonic()+3600
        while True:
            live=psutil.pid_exists(launch['pid'])
            if live:
                p=psutil.Process(launch['pid'])
                if abs(p.create_time()-expected)>.05 or 'evaluate_history_milestones' not in p.cmdline():raise RuntimeError('History evaluation PID identity mismatch')
            path=base/'history-trajectory/report.json';r=read(path) if path.exists() else None
            if r and r['status']=='FAIL':raise RuntimeError('History evaluation failed; no retry')
            if not live:
                if not r or r['status']!='PASS_HISTORY_FIVE_POINT_TRAJECTORY':raise RuntimeError('History evaluation exited incomplete')
                break
            if time.monotonic()>deadline:raise RuntimeError('Explicit1hour history evaluation deadline exceeded')
            time.sleep(5)
        if any((p.info['name'] or '').lower()=='th123.exe' for p in psutil.process_iter(['name'])):raise RuntimeError('Native resource still owned')
        if not all(sha(ROOT/f)==h for f,h in pins.items()):raise RuntimeError('Validated source changed while waiting')
        command=[sys.executable,'-B',str(ROOT/'rl/run.py'),'train_position_combined',
            '--without-position-history','--history-trajectory-report',str(base/'history-trajectory/report.json'),
            '--output',str(base/'control')]
        state.update(status='RUNNING_MATCHED_CONTROL100',command=command);atomic_json(base/'queue.json',state)
        with (base/'control.stdout.log').open('x') as stdout,(base/'control.stderr.log').open('x') as stderr:
            child=subprocess.Popen(command,cwd=ROOT,stdout=stdout,stderr=stderr)
            state.update(child_pid=child.pid);atomic_json(base/'queue.json',state)
            code=child.wait()
        if code:raise RuntimeError(f'Control exited{code}; no automatic restart')
        r=read(base/'control/report.json')
        if r['status']!='PASS_NO_POSITION_MATCHED100' or len(r['training_games'])!=100:raise RuntimeError('Control budget/evaluation incomplete')
        if not all(sha(ROOT/f)==h for f,h in pins.items()):raise RuntimeError('Fixed queue source changed')
        summarize(base,r);state.update(status='PASS_MATCHED_HISTORY_CONTROL',finished=time.time())
    except BaseException as error:
        import traceback
        state.update(status='BLOCKED',error=repr(error),traceback=traceback.format_exc(),finished=time.time());raise
    finally:atomic_json(base/'queue.json',state)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
