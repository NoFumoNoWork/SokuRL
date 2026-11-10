"""Wait for a completed pure-PPO stage, then extend its exact optimizer lineage."""
import argparse
import json
import os
from pathlib import Path
import time
import traceback


def remaining_budget(parent, target):
    count=len(parent['training_games'])
    if parent['status']=='VERIFIED_CHECKPOINT_HANDOFF':
        if (not parent.get('joint_checkpoint_verified') or not parent.get('source_process_stopped') or
                not parent.get('dll_restored') or not parent.get('discard_partial_rollout') or
                parent.get('actual_games')!=count or not 0<count<=parent['budget']):
            raise ValueError('Explicit joint-checkpoint handoff required')
    elif parent['status']!='PASS_TRAINING' or parent.get('actual_games')!=count or count!=parent['budget']:
        raise ValueError('Completed exact-budget parent required')
    if not count<target<=10000:raise ValueError('Strict extension through at most10000 required')
    return target-count


def verify_performance_gate(value,*,accepted_limit=None):
    statuses=('PASS_WALLTIME_GATE',) if accepted_limit is None else ('PASS_WALLTIME_GATE','FAIL_WALLTIME_GATE')
    limit=126 if accepted_limit is None else accepted_limit
    if (not 0<limit<=136.4 or value.get('status') not in statuses or value.get('lanes')!=4 or
            value.get('complete_games',0)<4 or
            not 0<value.get('mean_lane_wall_seconds',float('inf'))<=limit or
            not value.get('dll_restored') or value.get('exact_native_parity',0)<128):
        raise ValueError('Measured four-lane <=126s complete-game performance gate required')


def run(args):
    from soku_rl.rl.source_stream import atomic_json
    from soku_rl.rl.settlement_labels import sha256,check_file
    import psutil
    root=Path(__file__).resolve().parents[2]
    out=args.output.resolve();parent=args.parent.resolve()
    verify_performance_gate(json.loads(args.performance_receipt.read_text()),accepted_limit=args.accepted_wall_seconds)
    if not out.is_relative_to(Path('P:/SokuRL/runs')) or out.exists():raise ValueError('Fresh P run required')
    if not 1000<args.total_games<=10000:raise ValueError('Approved extension1001..10000 required')
    source_sha=sha256(__file__)
    out.mkdir(parents=True)
    report=dict(status='WAITING_PARENT',pid=os.getpid(),started=time.time(),parent=str(parent),
        cumulative_budget=args.total_games,additional_games=[],cycles=[],source_sha256=source_sha)
    atomic_json(out/'report.json',report)
    original=json.loads((parent/'report.json').read_text())
    try:
        if not args.verified_handoff:
            launch=json.loads((parent.parent/'launch.json').read_text())
            process=psutil.Process(original['pid']);creation=process.create_time()
            if original['pid']!=launch['pid'] or parent.as_posix() not in ' '.join(process.cmdline()).replace('\\','/'):
                raise ValueError('Parent identity mismatch')
            while True:
                state=json.loads((parent/'report.json').read_text())
                report.update(parent_completed=len(state['training_games']),parent_status=state['status'])
                atomic_json(out/'report.json',report)
                if state['status']=='PASS_TRAINING':break
                if state['status'] not in ('PREPARING','TRAINING'):raise RuntimeError('Parent did not complete: '+state['status'])
                if not process.is_running() or process.create_time()!=creation or process.status()==psutil.STATUS_ZOMBIE:
                    raise RuntimeError('Parent exited without completed-stage receipt')
                time.sleep(15)
            process.wait(timeout=60)
        state=json.loads((parent/'report.json').read_text())
        if args.verified_handoff and state['status']!='VERIFIED_CHECKPOINT_HANDOFF':
            raise ValueError('Not an explicit verified handoff')
        additional=remaining_budget(state,args.total_games)
        if not state.get('dll_restored'):raise RuntimeError('Parent restoration unverified')
        check_file(parent/'final.zip',state['final_sha256'])
        check_file(__file__,source_sha)
        pin=json.loads((parent/('source-identity.json' if args.verified_handoff else 'identity.json')).read_text())
        for relative,digest in pin['files'].items():check_file(root/relative,digest)
        report.update(status='PREPARING_CONTINUATION',parent_games=len(state['training_games']),
            requested_additional=additional,parent_final_sha256=state['final_sha256'])
        atomic_json(out/'report.json',report)
        if args.fast_runtime:
            from soku_rl.rl.fast_rollout import fast_runtime
            with fast_runtime() as counters:
                train(args,out,parent,state,report)
                report['fast_runtime']=counters
        else:train(args,out,parent,state,report)
    except BaseException:
        report.update(status='BLOCKED',error=traceback.format_exc(),finished=time.time());raise
    finally:atomic_json(out/'report.json',report)


def train(args,out,parent,source,report):
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from stable_baselines3.common.callbacks import CallbackList
    from stable_baselines3.common.logger import configure
    from event_bc import private_game,package
    from finetune_event_choice import native_view
    from train_pure4200 import HardStarts
    from train_factual_churn_audit import save_verified,DecisionCount
    from train_factual_history_bc import pin_sources
    from train_response_window import zero_state
    from train_action63 import AuditCallback
    from soku_rl.rl.combat_branch_bc import ActualRecurrentHistory
    from soku_rl.rl.response_window_ppo import ResponseCallback
    from soku_rl.rl.factual_history_ppo import FactualHistoryView,FactualHistoryPPO
    from soku_rl.rl.ppo import parameter_hash
    from soku_rl.rl.settlement_labels import sha256,check_file
    from soku_rl.rl.source_stream import atomic_json
    from soku_rl.rl.source_training import tree_equal
    root=Path(__file__).resolve().parents[2]
    for key in ('TEMP','TMP','TORCH_HOME','CUDA_CACHE_PATH','MPLCONFIGDIR'):
        path=out/key;path.mkdir();os.environ[key]=str(path)
    torch.set_num_threads(1);torch.manual_seed(args.seed)
    cfg=OmegaConf.to_container(OmegaConf.load(parent/'environment.yaml'),resolve=True)
    cfg['runtime']['game_directory']=str(out/'game');cfg['output']=str(out)
    if getattr(args, 'fresh_reset', False):
        cfg['runtime']['fresh_reset'] = True
    weather_seed = getattr(args, 'weather_seed', None)
    if weather_seed is not None:
        cfg['runtime']['command'] = [str(root/'.venv/python.exe'), '-B',
            str(root/'rl/tools/weather_rollout_worker.py'), '--interval-frames', '240',
            '--typhoon-probability', '0.5', '--weather-seed', str(weather_seed)]
    OmegaConf.save(OmegaConf.create(cfg),out/'environment.yaml')
    model=FactualHistoryPPO.load(parent/'final.zip',device='cpu')
    if model.num_timesteps!=source['cycles'][-1]['transitions'] or model._n_updates!=source['cycles'][-1]['updates']:
        raise RuntimeError('Parent model counters differ from receipt')
    if not model.policy.optimizer.state:raise RuntimeError('Parent Adam state missing')
    before=parameter_hash(model.policy);adam=model.policy.optimizer.state_dict()
    current=out/'initial.zip';model=save_verified(model,current)
    if parameter_hash(model.policy)!=before or not tree_equal(adam,model.policy.optimizer.state_dict()):
        raise RuntimeError('Continuation changed policy or Adam')
    report.update(initial_parameter_hash=before,initial_transitions=model.num_timesteps,
        initial_updates=model._n_updates,exact_optimizer_restore=True,
        reward='unchanged parent netHP+terminal',bc_updates=0,churn=0,hard_probability=source['hard_probability'])
    pins=pin_sources(out)
    private_game(root/'rl/runs/post-reboot-startup-20261101/game',out/'game',
                 bridge=getattr(args, 'bridge', None))
    dll=out/'game/modules/SokuRLBridge/SokuRLBridge.dll';dll_hash=sha256(dll)
    os.environ.update(SOKURL_GAME_DIR=str(out/'game'),SOKURL_ANIMATION_PLAYERS_ONLY='1',SOKURL_COMPACT_OBSERVATION='0',SOKURL_COMBAT_PROVENANCE_V10='1')
    for key in ('SOKURL_FAST_RESET_PROVIDER','SOKURL_ISOLATED_GAME_ROOT'):os.environ.pop(key,None)
    scripts=package(root/'rl/runs/event-bc-features-final-20261026/effective.yaml')
    completed=report['parent_games'];phase=0
    last_flush=completed;last_progress=0.;metric_sums={};metric_counts={}
    report.update(summary_games=args.summary_games,checkpoint_games=args.summary_games,
                  diagnostic_feedback_snapshots=not args.fast_runtime)
    try:
        if weather_seed is not None:
            from train_mixed_weather_ppo import verify_weather_runtime
            report['status'] = 'VERIFYING_WEATHER'
            atomic_json(out/'report.json', report)
            report['weather_smoke'] = verify_weather_runtime(model, cfg, out, args.seed, scripts)
            atomic_json(out/'report.json', report)
        while completed+len(report['additional_games'])<args.total_games:
            remaining=args.total_games-completed-len(report['additional_games'])
            lanes=4 if remaining>=4 else 1;quota=remaining-3 if lanes==4 else remaining
            folder=out/f'phase-{phase}';folder.mkdir()
            with native_view(cfg,folder,'student',args.seed+phase,lanes,scripts) as (raw,base,backend):
                starts=HardStarts(raw,source['hard_pool'],args.seed+phase+101,source['hard_probability'])
                view=FactualHistoryView(base)
                model=FactualHistoryPPO.load(current,env=view,device='cpu',force_reset=True)
                zero_state(model,lanes);model.set_logger(configure(str(folder/'scalars'),['csv']))
                response=ResponseCallback(base,narrow_stun=True,apply_response_filter=False)
                history=ActualRecurrentHistory();audit=AuditCallback(folder,limit=quota)
                callbacks=CallbackList([history,response,DecisionCount(response),audit])
                prefix=list(report['additional_games'])
                while len(audit.episodes)<quota:
                    if len(report['cycles'])>=100000:raise RuntimeError('Finite cycle cap exceeded')
                    before=parameter_hash(model.policy);updates=model._n_updates;t=time.perf_counter()
                    model.learn(model.n_steps*lanes,callback=callbacks,reset_num_timesteps=False,log_interval=None)
                    full=model.rollout_buffer.full
                    if full:
                        if parameter_hash(model.policy)==before:raise RuntimeError('Actor did not update')
                        history.refresh(model)
                    elif parameter_hash(model.policy)!=before or model._n_updates!=updates:
                        raise RuntimeError('Partial rollout updated policy')
                    report['additional_games']=prefix+[dict(row,phase=phase) for row in audit.episodes]
                    cumulative=completed+len(report['additional_games'])
                    if cumulative>args.total_games:raise RuntimeError('Budget exceeded')
                    report['cycles'].append(dict(games=cumulative,seconds=time.perf_counter()-t,
                        full_rollout=full,transitions=model.num_timesteps,updates=model._n_updates))
                    report.update(status='TRAINING',cumulative_completed=cumulative,phase=phase,
                        runtime_identity=backend.identity,starts=starts.counts)
                    for key,value in (model.logger.name_to_value.items() if full else ()):
                        if key.startswith('train/') and isinstance(value,(int,float,np.number)):
                            metric_sums[key]=metric_sums.get(key,0.)+float(value)
                            metric_counts[key]=metric_counts.get(key,0)+1
                    if cumulative//args.summary_games>last_flush//args.summary_games or len(audit.episodes)>=quota:
                        for key,value in metric_sums.items():model.logger.record(key,value/metric_counts[key])
                        model.logger.dump(model.num_timesteps)
                        metric_sums.clear();metric_counts.clear()
                        model.save(folder/'latest.zip')
                        atomic_json(folder/'latest.receipt.json',dict(sha256=sha256(folder/'latest.zip'),
                            cumulative_games=cumulative,transitions=model.num_timesteps,updates=model._n_updates))
                        atomic_json(out/'report.json',report)
                        print('PPO_CUMULATIVE',cumulative,len(report['cycles']),flush=True)
                        last_flush=cumulative
                    if time.monotonic()-last_progress>=60:
                        atomic_json(out/'progress.json',dict(status='TRAINING',cumulative_completed=cumulative,
                            transitions=model.num_timesteps,updates=model._n_updates,phase=phase,at=time.time()))
                        last_progress=time.monotonic()
                current=folder/'final.zip';model=save_verified(model,current)
            if sha256(dll)!=dll_hash:raise RuntimeError('DLL restoration mismatch')
            phase+=1
        save_verified(model,out/'final.zip')
        for relative,digest in pins.items():check_file(root/relative,digest)
        report.update(status='PASS_TRAINING',finished=time.time(),final_sha256=sha256(out/'final.zip'))
    finally:report['dll_restored']=sha256(dll)==dll_hash


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--parent',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--total-games',type=int,default=10000)
    parser.add_argument('--seed',type=int,default=20261108)
    parser.add_argument('--fast-runtime',action='store_true')
    parser.add_argument('--summary-games',type=int,choices=(10,),default=10)
    parser.add_argument('--performance-receipt',type=Path,required=True)
    parser.add_argument('--accepted-wall-seconds',type=float)
    parser.add_argument('--verified-handoff',action='store_true')
    run(parser.parse_args())
