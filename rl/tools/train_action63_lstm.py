"""Bounded opt-in recurrent student PPO. Teacher sequence BC is separate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from omegaconf import OmegaConf
from stable_baselines3.common.logger import configure

from train_takeover import game_view
from train_action63 import route_private_game,AuditCallback
from game_runtime.identity import fingerprints
from soku_rl.rl.action63 import Action63View
from soku_rl.rl.cross_teaching import OriginalGodPolicy,TeacherInputAdapter
from soku_rl.policy.god.package import ScriptPackage
from soku_rl.rl.frame_decisions import NativeDurationCallback
from stable_baselines3.common.callbacks import CallbackList
from soku_rl.rl.recurrent_action63 import (
    CONTRACT,Action63RecurrentPPO,RecurrentAction63Policy,recurrent_policy_kwargs)
from soku_rl.rl.ppo import parameter_hash

ROOT=Path(__file__).resolve().parents[2]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--environment-config',type=Path,required=True,help='Resolved existing training environment YAML')
    parser.add_argument('--config',type=Path,default=ROOT/'rl/config/action63_lstm256.yaml')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--game-directory',type=Path,required=True)
    parser.add_argument('--rollouts',type=int,required=True)
    parser.add_argument('--seed',type=int,default=20261025)
    parser.add_argument('--smoke',action='store_true',help='One16step rollout,1epoch only; not formal training evidence')
    args=parser.parse_args()
    out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs') or not 1<=args.rollouts<=1000:
        raise ValueError('Fresh runs output and explicit finite rollout budget required')
    cfg=OmegaConf.to_container(OmegaConf.load(args.environment_config),resolve=True)
    recurrent=OmegaConf.to_container(OmegaConf.load(args.config),resolve=True)
    expected=dict(schema=CONTRACT['schema'],initialization='fresh_only',decision_frames=4,
        observation_width=1481,actions=63,actor_lstm_hidden_size=256,critic_lstm_hidden_size=256,
        n_lstm_layers=1,shared_lstm=False,state_residual='actor_current_state_residual_v2')
    if any(recurrent.get(k)!=v for k,v in expected.items()):raise ValueError('LSTM256 contract mismatch')
    if cfg['num_envs']!=2 or cfg['runtime']['fixed_weather']!='clear' or not cfg['runtime']['cards_disabled']:
        raise ValueError('Existing two-lane Clear/no-card environment required')
    route_private_game(cfg,args.game_directory)
    cfg['runtime']['command']=[str(ROOT/'.venv/python.exe'),'-B',str(ROOT/'rl/tools/rollout_worker.py')]
    cfg['runtime']['fresh_reset']=True
    cfg['output']=str(out);cfg['seed']=args.seed
    settings=dict(recurrent['ppo'])
    if args.smoke:
        if args.rollouts!=1:raise ValueError('Smoke has exactly one rollout')
        settings.update(n_steps=16,batch_size=16,n_epochs=1)
    torch.set_num_threads(int(cfg['rl']['cpu_threads']))
    spec=cfg['rl']['kickstarting']['teacher']
    package=ScriptPackage(ROOT/spec['package'],ROOT/spec['api_source'])
    out.mkdir(parents=True)
    OmegaConf.save(OmegaConf.create(cfg),out/'environment.yaml')
    OmegaConf.save(OmegaConf.create(dict(recurrent,ppo=settings)),out/'effective.yaml')
    report=dict(status='RUNNING',contract=CONTRACT,source=fingerprints(),seed=args.seed,
        teacher_supervision=False,teacher_trajectory_in_ppo=False,initialization='FRESH_RANDOM',
        budget_rollouts=args.rollouts,smoke=args.smoke,cycles=[],
        notes='No feedforward weights/optimizer restored. SequenceActorBC API tested separately; no automatic old shuffled-label BC attachment.')
    start=time.perf_counter()
    try:
        with game_view(cfg,out,'lstm',args.seed,num_envs=2) as (raw,interface,backend):
            if Path(backend.identity['game_directory']).resolve()!=args.game_directory.resolve():
                raise RuntimeError('Worker game directory mismatch')
            raw.player='balanced';raw.opponents=[OriginalGodPolicy(package,'00_reimu_main.ai')]
            raw.env=TeacherInputAdapter(raw.env)
            view=Action63View(raw,interface,package,supervisor=None,audit_feedback=True)
            model=Action63RecurrentPPO(RecurrentAction63Policy,view,device='cpu',seed=args.seed,
                policy_kwargs=recurrent_policy_kwargs(),**settings)
            model.set_logger(configure(str(out/'scalars'),['csv']))
            callback=CallbackList([NativeDurationCallback(),AuditCallback(out,limit=None)])
            model.save(out/'initial')
            for cycle in range(args.rollouts):
                before=parameter_hash(model.policy);frames=view.native_frames.copy();t=time.perf_counter()
                model.learn(model.n_steps*2,callback=callback,reset_num_timesteps=False)
                after=parameter_hash(model.policy)
                if before==after:raise RuntimeError('No recurrent PPO parameter update')
                model.save(out/f'checkpoint-{cycle+1:04d}')
                report['cycles'].append(dict(cycle=cycle,seconds=time.perf_counter()-t,
                    native_frames=(view.native_frames-frames).tolist(),
                    student_transitions=model.num_timesteps,ppo_updates=model._n_updates,
                    parameter_before=before,parameter_after=after,
                    duration_values=np.unique(model.rollout_buffer.durations).tolist()))
            restored=Action63RecurrentPPO.load(out/f'checkpoint-{args.rollouts:04d}.zip',env=view,device='cpu')
            if parameter_hash(restored.policy)!=parameter_hash(model.policy):raise RuntimeError('Saved policy identity mismatch')
            report.update(status='PASS_NATIVE_RECURRENT_PPO_SMOKE' if args.smoke else 'PASS_BOUNDED_RECURRENT_PPO',
                native_frames=view.native_frames.tolist(),checkpoint_restore=True,
                note='Saved weights/optimizer validated; live game+LSTM state resumption not claimed. New process starts fresh episodes.')
    except Exception as error:
        report.update(status='FAIL',error=repr(error));raise
    finally:
        report['wall_seconds']=time.perf_counter()-start
        report['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        (out/'report.json').write_text(json.dumps(report,indent=2,default=str),encoding='utf-8')
    print(json.dumps(report,indent=2,default=str))


if __name__=='__main__':main()
