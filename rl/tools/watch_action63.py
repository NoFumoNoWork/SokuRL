"""Read-only progress viewer. Never restarts, resets or controls a game."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import statistics
import time

import psutil


def read_json(path):
    try:return json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError,ValueError):return None


def snapshot(run):
    launches=sorted(run.glob('background-launch*.json'),key=lambda p:p.stat().st_mtime,reverse=True)
    launch=next((r for p in launches if (r:=read_json(p))),{})
    session=Path(launch.get('output',run/'session')).resolve()
    if not session.is_relative_to(run.resolve()):raise ValueError('Session must stay under run directory')
    train=session/'train'
    final=read_json(train/'report.json')
    report=final or read_json(train/'progress.json') or {}
    episodes=[]
    try:
        for line in (train/'student-episodes.jsonl').read_text(encoding='utf-8').splitlines():
            try:episodes.append(json.loads(line))
            except ValueError:pass  # Ignore an incomplete append, never modify it.
    except OSError:pass
    recent=episodes[-100:]
    pid=launch.get('pid');alive=None
    if pid:
        try:
            process=psutil.Process(pid)
            alive=process.is_running() and str(run).replace('\\','/').lower() in ' '.join(process.cmdline()).replace('\\','/').lower()
        except psutil.NoSuchProcess:alive=False
        except psutil.AccessDenied:pass
    done=report.get('student_games_completed',len(episodes))
    done=max(done,len(episodes))
    target=report.get('student_game_target',launch.get('additional_games'))
    status=report.get('status','STARTING')
    if final is None and alive is False:status='PROCESS_EXITED_WITHOUT_FINAL_REPORT'
    elif final is None and done:status='RUNNING' if alive else 'PROGRESS_PRESENT_LIVENESS_UNKNOWN'
    cycles=report.get('cycles',[])
    latest=cycles[-1] if cycles else {}
    updates=[c['update'] for c in cycles]
    stamps=[f.stat().st_mtime for f in (train/'progress.json',train/'student-episodes.jsonl',train/'report.json') if f.exists()]
    age=time.time()-max(stamps) if stamps else None
    wins=sum(e.get('outcome')==('p1_win' if e.get('learner_seat')==0 else 'p2_win') for e in recent)
    elapsed=None
    if launch.get('started'):
        try:elapsed=max(0.,time.time()-datetime.fromisoformat(launch['started']).timestamp())
        except ValueError:pass
    seconds=report.get('seconds',elapsed)
    return dict(node=launch.get('node'),status=status,pid=pid,launcher_alive=alive,session=str(session),
        completed_games=done,target_games=target,seconds=seconds,
        progress_age_seconds=age,stale_warning=bool(alive and age is not None and age>180),
        estimated_remaining_seconds=(seconds/done*(target-done) if seconds and done and target and not final else None),
        rollout_count=len(cycles),bc_updates=report.get('bc_updates',0),
        fresh_labels=sum(u['rows'] for u in updates),bc_presentations=sum(u['sample_presentations'] for u in updates),
        phase_transitions=report.get('phase_student_transitions',0),
        recent_games=len(recent),recent_wins=wins,
        recent_mean_damage=(statistics.mean(e.get('reward_parts',{}).get('damage_dealt',0) for e in recent) if recent else None),
        recent_mean_frames=(statistics.mean(e['episode']['l'] for e in recent) if recent else None),
        last_ppo=latest.get('ppo_metrics'),last_bc_kl=latest.get('update',{}).get('cumulative_kl'),
        latest_checkpoint=read_json(train/'resume.json'),restoration=read_json(session/'restoration.json'),
        error=report.get('error'),read_only=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--watch',action='store_true')
    p.add_argument('--interval',type=float,default=10.)
    args=p.parse_args()
    if args.interval<1:p.error('interval must be at least1second')
    try:
        while True:
            result=snapshot(args.run.resolve())
            print(json.dumps(result,indent=2,ensure_ascii=False),flush=True)
            if not args.watch or result['status'] not in ('STARTING','RUNNING','PROGRESS_PRESENT_LIVENESS_UNKNOWN'):break
            time.sleep(args.interval)
    except KeyboardInterrupt:pass


if __name__=='__main__':main()
