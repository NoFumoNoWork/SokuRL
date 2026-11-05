"""Bounded supervisor: restart transient failures only from a verified bundle."""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from soku_rl.rl.action63_resume import atomic_json,read_checkpoint

ROOT=Path(__file__).resolve().parents[2]
TRANSIENT=('TimeoutError','ConnectionError','BrokenPipeError','EOFError','WinError',
           'worker exited','Worker exited','reset_episode','timed out')


def restart_allowed(report):
    return report.get('status')=='FAIL' and any(s in report.get('error','') for s in TRANSIENT)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--smoke-report',type=Path,required=True)
    p.add_argument('--max-restarts',type=int,default=3)
    p.add_argument('--student-games',type=int,default=800)
    p.add_argument('--initial-policy',type=Path)
    p.add_argument('--disable-teacher',action='store_true')
    args=p.parse_args();out=args.output.resolve()
    if (out.exists() or not out.is_relative_to(ROOT/'rl/runs') or not 0<=args.max_restarts<=3
            or not 1<=args.student_games<=800):
        raise ValueError('Fresh project-local output and restart cap0..3 required')
    out.mkdir(parents=True);(out/'temp').mkdir()
    os.environ['TEMP']=os.environ['TMP']=str(out/'temp')
    state=dict(status='STARTING',pid=os.getpid(),student_games_target=args.student_games,attempts=[],max_restarts=args.max_restarts,
        teacher_guidance_enabled=not args.disable_teacher,
        recovery='verified complete PPO/BC phases only; incomplete rollout and live game discarded, no stale Lua restore')
    bundle=None
    try:
        for attempt in range(args.max_restarts+1):
            if (out/'STOP').exists():state['status']='STOPPED_BEFORE_NEXT_ATTEMPT';break
            destination=out/f'attempt-{attempt:03d}'
            command=['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',
                str(ROOT/'rl/tools/run_action63_session.ps1'),'-Mode','Train','-Output',str(destination),
                '-Config',str(args.config.resolve()),'-SmokeReport',str(args.smoke_report.resolve()),
                '-StudentGames',str(args.student_games),
                '-StopFile',str(out/'STOP')]
            if bundle:command+=['-ResumeBundle',str(bundle)]
            elif args.initial_policy:command+=['-InitialPolicy',str(args.initial_policy.resolve())]
            if args.disable_teacher:command+=['-DisableTeacher']
            with (out/f'launcher-{attempt:03d}.log').open('w',encoding='utf-8') as stream:
                process=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW)
                row=dict(number=attempt,pid=process.pid,output=str(destination),command=command,
                    resume_bundle=str(bundle) if bundle else None)
                state['attempts'].append(row);state['status']='RUNNING'
                while process.poll() is None:
                    atomic_json(out/'monitor.json',state);time.sleep(5)
                row['exit_code']=process.returncode
            report_path=destination/'train/report.json'
            if not report_path.is_file():raise RuntimeError('No trainer report; do not guess a restart state')
            report=json.loads(report_path.read_text(encoding='utf-8'))
            restored=json.loads((destination/'restoration.json').read_text(encoding='utf-8-sig'))
            deployment=json.loads((destination/'deployment/deployment.json').read_text(encoding='utf-8-sig'))
            if not restored.get('settings_restored') or not deployment.get('restored'):
                raise RuntimeError('Deployment restoration failed; restart prohibited')
            row.update(trainer_status=report['status'],completed_student_games=report.get('student_games_completed',0))
            if report['status']=='PASS_GAME_QUOTA':state['status']=f'PASS_{args.student_games}_STUDENT_GAMES';break
            if report['status']=='STOPPED_BY_REQUEST':state['status']='STOPPED_BY_REQUEST';break
            if not restart_allowed(report):raise RuntimeError('Non-transient training failure; no automatic fallback')
            checkpoint=read_checkpoint(destination/'train/resume.json',ROOT)
            bundle=Path(checkpoint['manifest']);row['committed_resume']=checkpoint
            if attempt==args.max_restarts:raise RuntimeError('Finite automatic-restart budget exhausted')
            state['status']='RESUMING_COMMITTED_PHASE';atomic_json(out/'monitor.json',state)
        else:raise RuntimeError('Supervisor exited without a terminal status')
    except BaseException as error:
        state.update(status='BLOCKED',error=repr(error));raise
    finally:atomic_json(out/'monitor.json',state)


if __name__=='__main__':main()
