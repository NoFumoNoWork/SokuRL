"""Explicit operator stop at a verified saved PPO boundary, never a native restore."""
import argparse,json,os,shutil,time,traceback
from pathlib import Path


def complete_ledger(report, rows):
    saved=report['training_games']
    if len(rows)<len(saved):raise ValueError('Episode ledger shorter than checkpoint report')
    for before,after in zip(saved,rows):
        if {k:v for k,v in before.items() if k!='phase'}!=after:
            raise ValueError('Saved report and chronological game ledger differ')
    if [r['number'] for r in rows]!=list(range(1,len(rows)+1)):
        raise ValueError('Noncontiguous completed-game ledger')
    return [dict(row,phase=0) for row in rows]


def run(args):
    import psutil,torch
    from soku_rl.rl.factual_history_ppo import FactualHistoryPPO
    from soku_rl.rl.ppo import parameter_hash
    from soku_rl.rl.settlement_labels import sha256,check_file
    from soku_rl.rl.source_stream import atomic_json
    from train_factual_churn_audit import save_verified
    root=Path(__file__).resolve().parents[2];parent=args.parent.resolve();out=args.output.resolve()
    if not out.is_relative_to(Path('P:/SokuRL/runs')) or out.exists():raise ValueError('Fresh P handoff required')
    torch.set_num_threads(1);out.mkdir(parents=True)
    initial=json.loads((parent/'report.json').read_text());launch=json.loads((parent.parent/'launch.json').read_text())
    proc=psutil.Process(initial['pid'])
    if proc.pid!=launch['pid'] or 'train_pure4200' not in ' '.join(proc.cmdline()) or parent.as_posix() not in ' '.join(proc.cmdline()).replace('\\','/'):
        raise ValueError('Unexpected training process identity')
    if initial['status']!='TRAINING':raise ValueError('Only explicit running PPO handoff supported')
    attempts=[];suspended=False;stopped=False
    try:
        for index in range(5):
            attempt=out/f'attempt-{index}';attempt.mkdir()
            proc.suspend();suspended=True
            try:
                source=json.loads((parent/'report.json').read_text())
                source_path=parent/f"phase-{source['phase']}"/'latest.zip'
                shutil.copy2(source_path,attempt/'checkpoint.zip')
                check_file(attempt/'checkpoint.zip',sha256(source_path))
                model=FactualHistoryPPO.load(attempt/'checkpoint.zip',device='cpu')
                cycle=source['cycles'][-1]
                if (model.num_timesteps,model._n_updates)!=(cycle['transitions'],cycle['updates']):
                    raise ValueError('Saved model and report are not the same rollout boundary')
                if not cycle['full_rollout'] or not model.policy.optimizer.state:
                    raise ValueError('Full saved update with populated Adam required')
                rows=[json.loads(line) for line in (parent/f"phase-{source['phase']}"/'student-episodes.jsonl').read_text().splitlines()]
                games=complete_ledger(source,rows)
                pins=json.loads((parent/'identity.json').read_text())
                for path,digest in pins['files'].items():check_file(root/path,digest)
                atomic_json(attempt/'original-report.json',source)
                atomic_json(attempt/'complete-episodes.json',rows)
                marker=json.loads((parent/'game/private-runtime-owner.json').read_text())
                expected_dll=marker['bridge_sha256']
                check_file(parent/'game/modules/SokuRLBridge/SokuRLBridge.dll',expected_dll)
                restored=save_verified(model,out/'final.zip')
                actor_hash=parameter_hash(restored.policy)
                atomic_json(out/'joint-checkpoint.json',dict(status='VERIFIED_SAVED_ROLLOUT_BOUNDARY',
                    source_checkpoint=str(source_path),source_sha256=sha256(attempt/'checkpoint.zip'),
                    final_sha256=sha256(out/'final.zip'),policy_hash=actor_hash,adam_exact_roundtrip=True,
                    transitions=model.num_timesteps,updates=model._n_updates,
                    report_complete_games=len(source['training_games']),actual_complete_games=len(games),
                    completed_after_saved_report=len(games)-len(source['training_games']),
                    in_flight_rollout='Discarded; never reused for PPO',native_incomplete_games='Aborted, not counted as complete',
                    owner_pid=proc.pid,owner_created=proc.create_time()))
                break
            except BaseException:
                attempts.append(dict(attempt=index,error=traceback.format_exc()))
                proc.resume();suspended=False
                if index==4:raise
                time.sleep(1)
        children=proc.children(recursive=True)
        owned=[c for c in children if c.name().lower()=='th123.exe' or
            (c.name().lower()=='python.exe' and any('rollout_worker.py' in x for x in c.cmdline()))]
        if len([c for c in owned if c.name().lower()=='th123.exe'])!=4:
            raise ValueError('Expected precisely four owned games before shutdown')
        # Terminating only the caller closes its pipes. Existing worker finally closes the games.
        proc.terminate();stopped=True;proc.wait(timeout=10);suspended=False
        gone,alive=psutil.wait_procs(owned,timeout=60)
        if alive:raise RuntimeError('Worker/game cleanup incomplete: '+str([p.pid for p in alive]))
        check_file(parent/'game/modules/SokuRLBridge/SokuRLBridge.dll',expected_dll)
        shutil.copy2(parent/'environment.yaml',out/'environment.yaml')
        shutil.copy2(parent/'identity.json',out/'source-identity.json')
        source.update(status='VERIFIED_CHECKPOINT_HANDOFF',original_run=str(parent),
            training_games=games,actual_games=len(games),final_sha256=sha256(out/'final.zip'),
            joint_checkpoint_verified=True,source_process_stopped=True,dll_restored=True,
            source_policy_hash=actor_hash,discard_partial_rollout=True,attempts=attempts,
            ended=time.time(),handoff_not_original_stage_completion=True)
        atomic_json(out/'report.json',source)
        old=json.loads((parent/'report.json').read_text());old.update(status='INTERRUPTED_FOR_OPTIMIZED_CONTINUATION',
            handoff=str(out),source_process_stopped=True,dll_restored=True,finished=time.time())
        atomic_json(parent/'report.json',old)
        print('VERIFIED_HANDOFF',len(games),model.num_timesteps,model._n_updates,flush=True)
    except BaseException:
        atomic_json(out/'failure.json',dict(error=traceback.format_exc(),stopped=stopped,attempts=attempts));raise
    finally:
        if suspended and proc.is_running():proc.resume()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);run(p.parse_args())
