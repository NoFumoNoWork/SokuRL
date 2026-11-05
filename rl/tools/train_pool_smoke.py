"""Two bounded local PPO plumbing cases, not a learning efficacy experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import torch
from omegaconf import OmegaConf
from stable_baselines3.common.logger import configure
from train_takeover import game_view
from pilot_state_pool import load_pickle,prepare_config
from soku_rl.policy.god.package import ScriptPackage
from soku_rl.rl.pool_env import LocalPoolVecEnv
from soku_rl.rl.recurrent_action63 import Action63RecurrentPPO,RecurrentAction63Policy,recurrent_policy_kwargs
from soku_rl.rl.frame_decisions import NativeDurationCallback
from soku_rl.rl.ppo import parameter_hash

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser();p.add_argument('--pool',type=Path,required=True)
    p.add_argument('--coverage-report',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();root=args.pool.resolve();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs') or not root.is_relative_to(ROOT/'rl/runs'):
        raise ValueError('Existing project pool and fresh project output required')
    coverage=json.loads(args.coverage_report.read_text())
    if not coverage.get('all_node_projections_verified'):raise ValueError('All-node prefix coverage required')
    pool=json.loads((root/'pool.json').read_text());games={}
    for game in pool['games']:
        folder=root/game['path']
        for name,key in [('frames.pkl.gz','input_sha256'),('references.pkl.gz','reference_sha256')]:
            if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=game[key]:raise ValueError('Pool source changed')
        games[game['game_id']]=dict(game,records=load_pickle(folder/'frames.pkl.gz'),references=load_pickle(folder/'references.pkl.gz'))
    nodes=[n for n in pool['nodes'] if n['split']=='train']
    out.mkdir(parents=True);cfg=prepare_config(args.config,out)
    spec=cfg['rl']['kickstarting']['teacher'];package=ScriptPackage(ROOT/spec['package'],ROOT/spec['api_source'])
    torch.set_num_threads(1)
    report=dict(status='RUNNING',cases=[],budget='One32step rollout per case,128nativeF; not strength evaluation')
    begin=time.perf_counter()
    try:
        with game_view(cfg,out,'local',20261025,num_envs=1) as (raw,interface,backend):
            raw.reset();learning=raw.env
            for mode in ('dual','fixed_teacher'):
                view=LocalPoolVecEnv(learning,package,games,nodes,mode=mode,seat=0,length=128,seed=17)
                model=Action63RecurrentPPO(RecurrentAction63Policy,view,device='cpu',seed=1337,
                    learning_rate=3e-5,n_steps=32,batch_size=32,n_epochs=1,gamma=1,gae_lambda=.99,
                    ent_coef=.01,policy_kwargs=recurrent_policy_kwargs())
                model.set_logger(configure(str(out/mode),['csv']))
                before=parameter_hash(model.policy);t=time.perf_counter()
                model.learn(32*view.num_envs,callback=NativeDurationCallback())
                after=parameter_hash(model.policy)
                if before==after or len(view.windows)!=1:raise RuntimeError('Local PPO rollout/update boundary failed')
                if not view.windows[0]['truncated']:raise RuntimeError('Unexpected KO in chosen boundary smoke; inspect, do not invent timeout')
                model.save(out/f'{mode}-smoke')
                report['cases'].append(dict(mode=mode,seconds=time.perf_counter()-t,
                    initial_parameter_hash=before,final_parameter_hash=after,
                    student_decisions=model.num_timesteps,ppo_updates=model._n_updates,
                    physical_native_frames=view.physical_frames,learner_lanes=view.num_envs,
                    restores=view.restores,windows=view.windows,
                    bootstrap='RecurrentPPO terminal_observation and prior critic LSTM,TimeLimit.truncated=True',
                    teacher_actions_in_ppo=False))
                view.close()
            assert report['cases'][0]['initial_parameter_hash']==report['cases'][1]['initial_parameter_hash']
            assert report['cases'][0]['windows'][0]['node_id']==report['cases'][1]['windows'][0]['node_id']
            report['status']='PASS_LOCAL_RECURRENT_PPO_TWO_CONTROL_MODES'
    except Exception as error:
        report.update(status='BLOCKED',error=repr(error));raise
    finally:
        report['seconds']=time.perf_counter()-begin
        (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(dict(status=report['status'],seconds=report['seconds']),indent=2))


if __name__=='__main__':main()
