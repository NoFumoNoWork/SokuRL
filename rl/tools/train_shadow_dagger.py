"""Bounded Shadow validation and two complete PPO -> DAgger BC cycles.

No deployment here. Use Platform's existing Invoke-BridgeSession wrapper.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from omegaconf import OmegaConf
import torch
from stable_baselines3.common.logger import configure

from train_takeover import game_view
from train_cross_teaching import StudentEpisodeCallback
from game_runtime.identity import fingerprints
from soku_rl.policy.god.package import ScriptPackage
from soku_rl.rl.command_supervision import StudentTeacherPPO
from soku_rl.rl.cross_teaching import OriginalGodPolicy,TeacherInputAdapter
from soku_rl.rl.shadow_dagger import ShadowDAgger,ShadowDangerView,require_native_alignment
from soku_rl.rl.delayed_commands import encode
from soku_rl.rl.frame_decisions import DurationRolloutBuffer
from soku_rl.rl.takeover_training import ActorBC,save_bundle
from soku_rl.rl.ppo import parameter_hash

ROOT=Path(__file__).resolve().parents[2]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--observation',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--preflight-decisions',type=int,default=128)
    parser.add_argument('--cycles',type=int,default=2)
    parser.add_argument('--matching-decisions',type=int,default=128)
    args=parser.parse_args()
    out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs'):
        raise ValueError('new project-local output required')
    if (not 1<=args.preflight_decisions<=256 or args.cycles!=2
            or not 1<=args.matching_decisions<=256):
        raise ValueError('bounded preflight and exactly two rollout/update cycles')
    cfg=OmegaConf.to_container(OmegaConf.load(args.config),resolve=True)
    obs=OmegaConf.to_container(OmegaConf.load(args.observation),resolve=True)
    if cfg['num_envs']!=2 or cfg['runtime']['fixed_weather']!='clear' or not cfg['runtime']['cards_disabled']:
        raise ValueError('two balanced seats, Clear and cards disabled required')
    if obs['control']['decision_frames']!=4:
        raise ValueError('existing4F contract required')
    cfg['runtime']['command']=[str(ROOT/'.venv/python.exe'),'-B',str(ROOT/'rl/tools/rollout_worker.py')]
    cfg['runtime']['fresh_reset']=True
    cfg['algorithm']['opponents']=[dict(name='original-god',probability=1.,setup=dict(character=0,palette=0,deck=0),
        policy=dict(kind='rule',name='pressure',rules=cfg['rules']))]
    spec=cfg['rl']['kickstarting']['teacher']
    package=ScriptPackage(ROOT/spec['package'],ROOT/spec['api_source'])
    out.mkdir(parents=True)
    OmegaConf.save(OmegaConf.create(cfg),out/'effective.yaml')
    torch.set_num_threads(int(cfg['rl']['cpu_threads']))
    report=dict(status='RUNNING',seed=args.seed,source=fingerprints(),
        checkpoint=str(args.checkpoint.resolve()),checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        teacher=package.fingerprint,cycles=[],limits=[
            'Delay0 causal targets only; no future-frame teacher alignment.',
            'Full original scheduler/RNG parity after divergence is NOT established.',
            'Input receipt ordinal is not REP poll index; masks do not prove move legality.',
            'Finite engineering cycles do not establish policy strength.'])
    started=time.perf_counter();supervisor=None
    try:
        with game_view(cfg,out,'student',args.seed,num_envs=2) as (raw,interface,backend):
            raw.player='balanced';raw.opponents=[OriginalGodPolicy(package,'00_reimu_main.ai')]
            raw.env=TeacherInputAdapter(raw.env)
            supervisor=ShadowDAgger(package,spec,interface,seed=args.seed,out=out,
                batch_size=32,max_bc_steps=4,max_kl=.005)
            view=ShadowDangerView(raw,interface,package,supervisor=supervisor,
                special_slots=obs['special_slots'],danger=obs['danger'])
            model=StudentTeacherPPO.load(args.checkpoint,env=view,device='cpu',
                rollout_buffer_class=DurationRolloutBuffer,rollout_buffer_kwargs={},force_reset=True)
            if model.action_space.n!=620 or model.observation_space.shape!=(3539,):
                raise ValueError('unchanged3539/620 checkpoint required')
            report['ppo']=dict(n_steps=model.n_steps,batch_size=model.batch_size,n_epochs=model.n_epochs,
                gamma=model.gamma,gae_lambda=model.gae_lambda,learning_rate=model.learning_rate)
            model.set_random_seed(args.seed)
            model.set_logger(configure(str(out/'scalars'),['csv']))
            bc=ActorBC(model,.1,.001);model.command_supervision=supervisor,bc
            initial=parameter_hash(model.policy)
            observations=view.reset();t=time.perf_counter()
            for _ in range(args.preflight_decisions):
                actions,_=model.predict(observations,deterministic=False)
                observations,rewards,dones,infos=view.step(actions)
            if parameter_hash(model.policy)!=initial or bc.updates:
                raise RuntimeError('Shadow preflight changed student weights')
            report['preflight']=dict(seconds=time.perf_counter()-t,report=supervisor.report(),
                weights_unchanged=True,student_seats=list(raw.players.values()))
            (out/'preflight.json').write_text(json.dumps(report['preflight'],indent=2),encoding='utf-8')
            if not supervisor.counts['valid_labels']:
                raise RuntimeError('BLOCKED: no causal source labels on real student states')
            # Explicit B alignment test, not autonomous data and not PPO data.
            supervisor.samples.clear();observations=view.reset()
            old_counts=dict(supervisor.counts)
            supervisor.actor_source='source_alignment_diagnostic'
            supervisor.label_source='SOURCE_ALIGNMENT_DIAGNOSTIC'
            for _ in range(args.matching_decisions):
                actions,_=model.predict(observations,deterministic=False)
                for lane in range(view.num_envs):
                    if lane not in supervisor.actors:supervisor._start(view,lane)
                    controller=view.controllers[lane]
                    choice,valid,_=supervisor.select_label(supervisor.advice[lane],
                        supervisor.actors[lane],controller)
                    continuation=encode(next(i for i,e in enumerate(controller.catalog)
                                             if e['kind']=='continue'),0)
                    if valid:actions[lane]=encode(choice,0)
                    elif supervisor.adopted_plan(lane,continuation,None,False,controller):
                        actions[lane]=continuation
                observations,_,_,_=view.step(actions)
            if parameter_hash(model.policy)!=initial or bc.updates:
                raise RuntimeError('alignment diagnostic changed student weights')
            report['source_alignment']=dict(count_delta={k:supervisor.counts[k]-old_counts.get(k,0)
                for k in supervisor.counts},not_training_data=True,weights_unchanged=True)
            (out/'source-alignment.json').write_text(json.dumps(report['source_alignment'],indent=2),encoding='utf-8')
            # No existing verifier establishes intended-command success yet.
            # Do not unlock training just because some unrelated attack began.
            report['source_alignment']['intent_contract_verified']=False
            require_native_alignment(report['source_alignment']['count_delta'])
            supervisor.actor_source='student';supervisor.label_source='STUDENT_STATE_DAGGER'
            # No preflight row is claimed to belong to a PPO training rollout.
            supervisor.samples.clear();supervisor.reset();model._last_obs=None
            report['training_counts_before']=dict(supervisor.counts)
            callback=StudentEpisodeCallback(out)
            for cycle in range(args.cycles):
                t=time.perf_counter();before=parameter_hash(model.policy)
                frame_before=view.native_frames.copy();at=len(supervisor.updates)
                model.learn(model.n_steps*2,callback=callback,reset_num_timesteps=False)
                updates=supervisor.updates[at:]
                if len(updates)!=1:
                    raise RuntimeError('one full PPO rollout/update per cycle required')
                report['cycles'].append(dict(cycle=cycle,seconds=time.perf_counter()-t,
                    native_frames=(view.native_frames-frame_before).tolist(),
                    policy_before=before,policy_after=parameter_hash(model.policy),update=updates[0]))
                save_bundle(out/f'cycle-{cycle:04d}',model,bc,
                    dict(next_cycle=cycle+1,online_supervision=supervisor.save_state()),
                    dict(observation=view.observation_contract(),actions=620,teacher=package.fingerprint))
            report.update(status='PASS_BOUNDED_ENGINEERING_NOT_POLICY_PARITY',episodes=callback.episodes)
    except BaseException as error:
        report.update(status='BLOCKED' if str(error).startswith('BLOCKED:') else 'FAIL',error=repr(error))
        raise
    finally:
        report['wall_seconds']=time.perf_counter()-started
        if supervisor is not None:report['shadow']=supervisor.report()
        (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':main()
