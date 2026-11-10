"""Two independent PPO games with nested wall/CPU timers; no live-run edits."""
import argparse
from collections import defaultdict
from pathlib import Path
import json,os,time,traceback


class Timers:
    def __init__(self):
        self.stack=[];self.rows=defaultdict(lambda:dict(calls=0,wall=0.,cpu=0.,self_wall=0.,self_cpu=0.))

    def wrap(self,obj,attribute,key):
        original=getattr(obj,attribute)
        def measured(*args,**kwargs):
            started=time.perf_counter();cpu=time.process_time();node=[0.,0.];self.stack.append(node)
            try:return original(*args,**kwargs)
            finally:
                wall=time.perf_counter()-started;spent=time.process_time()-cpu;self.stack.pop()
                row=self.rows[key];row['calls']+=1;row['wall']+=wall;row['cpu']+=spent
                row['self_wall']+=wall-node[0];row['self_cpu']+=spent-node[1]
                if self.stack:self.stack[-1][0]+=wall;self.stack[-1][1]+=spent
        setattr(obj,attribute,measured)


def run(args):
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from stable_baselines3.common.callbacks import CallbackList
    from stable_baselines3.common.logger import configure
    from event_bc import private_game,package
    from finetune_event_choice import native_view
    from train_pure4200 import HardStarts
    from train_factual_churn_audit import DecisionCount,save_verified
    from train_factual_history_bc import pin_sources
    from train_response_window import zero_state
    from train_action63 import AuditCallback
    from soku_rl.rl.combat_branch_bc import ActualRecurrentHistory
    from soku_rl.rl.response_window_ppo import ResponseCallback
    from soku_rl.rl.factual_history_ppo import FactualHistoryView,FactualHistoryPPO
    from soku_rl.rl.ppo import parameter_hash
    from soku_rl.rl.settlement_labels import sha256,check_file
    from soku_rl.rl.source_stream import atomic_json
    root=Path(__file__).resolve().parents[2];out=args.output.resolve();parent=args.parent.resolve()
    if not out.is_relative_to(Path('P:/SokuRL/runs')) or out.exists():raise ValueError('Fresh P run required')
    out.mkdir(parents=True)
    for key in ('TEMP','TMP','MPLCONFIGDIR','TORCH_HOME','CUDA_CACHE_PATH'):
        p=out/key;p.mkdir();os.environ[key]=str(p)
    torch.set_num_threads(1);torch.manual_seed(args.seed)
    cfg=OmegaConf.to_container(OmegaConf.load(parent/'environment.yaml'),resolve=True)
    cfg['runtime']['game_directory']=str(out/'game');cfg['output']=str(out)
    OmegaConf.save(OmegaConf.create(cfg),out/'environment.yaml')
    source=json.loads((parent/'report.json').read_text())
    model=FactualHistoryPPO.load(parent/'initial.zip',device='cpu')
    if model.policy.optimizer.state:raise ValueError('Expected original BC-initialized fresh PPO')
    report=dict(status='PREPARING',pid=os.getpid(),started=time.time(),budget=args.games,lanes=args.lanes,
        baseline=str(parent/'initial.zip'),baseline_sha256=sha256(parent/'initial.zip'),
        original_training_unchanged=True,training_games=[],cycles=[],timers={})
    atomic_json(out/'report.json',report)
    pins=pin_sources(out);private_game(root/'rl/runs/post-reboot-startup-20261101/game',out/'game')
    dll=out/'game/modules/SokuRLBridge/SokuRLBridge.dll';baseline=sha256(dll)
    os.environ.update(SOKURL_GAME_DIR=str(out/'game'),SOKURL_ANIMATION_PLAYERS_ONLY='1',SOKURL_COMPACT_OBSERVATION='0',SOKURL_COMBAT_PROVENANCE_V10='1')
    for key in ('SOKURL_FAST_RESET_PROVIDER','SOKURL_ISOLATED_GAME_ROOT'):os.environ.pop(key,None)
    timers=Timers()
    try:
        scripts=package(root/'rl/runs/event-bc-features-final-20261026/effective.yaml')
        folder=out/'native';folder.mkdir()
        with native_view(cfg,folder,'student',args.seed,args.lanes,scripts) as (raw,base,backend):
            HardStarts(raw,source['hard_pool'],args.seed+101,source['hard_probability'])
            view=FactualHistoryView(base)
            # Assign the existing model to this diagnostic environment, never reload a live checkpoint.
            model=FactualHistoryPPO.load(parent/'initial.zip',env=view,device='cpu',force_reset=True)
            zero_state(model,args.lanes)
            model.set_logger(configure(str(out/'scalars'),['csv']))
            response=ResponseCallback(base,narrow_stun=True,apply_response_filter=False)
            history=ActualRecurrentHistory();audit=AuditCallback(folder,limit=args.games)
            callbacks=CallbackList([history,response,DecisionCount(response),audit])
            for obj,attr,key in [(view,'step_wait','environment_step'),(view,'reset','environment_reset'),
                (backend,'request','worker_ipc'),(model.policy,'forward','policy_inference'),
                (model,'train','ppo_update'),(history,'refresh','history_rebuild'),
                (audit,'_on_step','audit_and_feedback_log'),(response,'_on_rollout_end','response_classification'),
                (model.policy.features_extractor,'forward','spatial_features'),
                (model.policy.lstm_actor,'forward','actor_lstm'),(model.policy.lstm_critic,'forward','critic_lstm')]:
                timers.wrap(obj,attr,key)
            for name,module in model.policy.named_modules():
                if isinstance(module,torch.nn.TransformerEncoder):timers.wrap(module,'forward','transformer:'+name)
            # Per-lane elapsed time includes all intervening updates, not aggregate throughput.
            lane_start=[None]*args.lanes
            old_reset=view.reset
            def reset():
                result=old_reset();lane_start[:]=[time.perf_counter()]*args.lanes;return result
            view.reset=reset
            old_step=audit._on_step
            def step():
                before=len(audit.episodes);result=old_step();now=time.perf_counter()
                for row in audit.episodes[before:]:
                    lane=row['lane'];row['lane_wall_seconds']=now-lane_start[lane];lane_start[lane]=now
                return result
            audit._on_step=step
            start=time.perf_counter();previous=parameter_hash(model.policy)
            while len(audit.episodes)<args.games:
                if len(report['cycles'])>=80:raise RuntimeError('Bounded two-game cycle cap exceeded')
                t=time.perf_counter();model.learn(model.n_steps*args.lanes,callback=callbacks,reset_num_timesteps=False)
                if model.rollout_buffer.full:history.refresh(model)
                report['training_games']=audit.episodes
                report['cycles'].append(dict(seconds=time.perf_counter()-t,games=len(audit.episodes),
                    transitions=model.num_timesteps,updates=model._n_updates,full=model.rollout_buffer.full))
                report.update(status='TRAINING',timers=dict(timers.rows),runtime_identity=backend.identity,
                    interaction_seconds=time.perf_counter()-start)
                model.logger.dump(model.num_timesteps);atomic_json(out/'report.json',report)
                print('PROFILE',len(audit.episodes),len(report['cycles']),flush=True)
            if parameter_hash(model.policy)==previous:raise RuntimeError('No Actor update')
            report['actor_updated']=True
        # Remove timing closures before serializing the diagnostic policy.
        # No model is needed for continuation; retain only its plain state and counters.
        torch.save(dict(policy=model.policy.state_dict(),optimizer=model.policy.optimizer.state_dict(),
            timesteps=model.num_timesteps,updates=model._n_updates),out/'profile-final.pt')
        for path,digest in pins.items():check_file(root/path,digest)
        report.update(status='PASS_TWO_GAMES',finished=time.time(),timers=dict(timers.rows))
    except BaseException:
        report.update(status='FAIL',error=traceback.format_exc(),finished=time.time());raise
    finally:
        report['dll_restored']=sha256(dll)==baseline
        atomic_json(out/'report.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--lanes',type=int,choices=(1,4),default=1)
    p.add_argument('--games',type=int,default=2)
    p.add_argument('--fast-runtime',action='store_true')
    p.add_argument('--seed',type=int,default=202611071)
    args=p.parse_args()
    if args.fast_runtime:
        from soku_rl.rl.fast_rollout import fast_runtime
        with fast_runtime() as counters:
            run(args)
            from soku_rl.rl.source_stream import atomic_json
            atomic_json(args.output/'fast-runtime.json',counters)
    else:run(args)
