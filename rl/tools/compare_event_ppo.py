"""Bounded BC-init versus scratch local PPO over one verified native branch.

One complete current-policy rollout per arm; teacher trajectories never enter
PPO. The tiny matched comparison is plumbing evidence, not a strength result.
"""
import argparse
from collections import Counter
import copy
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from stable_baselines3.common.logger import configure
from omegaconf import OmegaConf

from event_bc import ROOT,fresh,private_game,package,pin_identity
from pilot_state_pool import prepare_config
from train_takeover import game_view
from soku_rl.env.encoding import AGENTS
from soku_rl.env.observation.shared_native import SCHEMA as SHARED,decode_shared
from soku_rl.rl.event_dataset import SCHEMA,load_game,read_json,sha256
from soku_rl.rl.cross_teaching import step_native_commands
from soku_rl.rl.state_pool import projection,digest
from soku_rl.rl.pool_env import LocalPoolVecEnv
from soku_rl.rl.recurrent_action63 import Action63RecurrentPPO
from soku_rl.rl.frame_decisions import NativeDurationCallback
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.source_stream import atomic_json


class AuditedLocalPool(LocalPoolVecEnv):
    """Aggregate existing controller receipts/HP without modifying native reads."""
    def __init__(self,*args,**kwargs):
        self.telemetry=[];self.anchor_hp=None
        super().__init__(*args,**kwargs)

    def hp(self):
        native=decode_shared(self.current[AGENTS[0]],schema=SHARED)
        return [float(p['hp']) for p in native.players]

    def reset(self):
        if self.anchor_hp is not None and self.elapsed:
            final=self.hp();seats=[]
            for s in self.controlled:
                attempts=self.controllers[s].attempts
                seats.append(dict(seat=s,damage_dealt=self.anchor_hp[1-s]-final[1-s],
                    damage_received=self.anchor_hp[s]-final[s],
                    command_attempts=len(attempts),commands=dict(Counter(a['command'] for a in attempts)),
                    generic_native_accepts=sum(a.get('native_action_accepted',False) for a in attempts),
                    matched_command_accepts=sum(a.get('accepted',False) for a in attempts)))
            self.telemetry.append(dict(node_id=self.node['node_id'],frames=self.elapsed,
                hp_before=self.anchor_hp,hp_after=final,seats=seats))
        result=super().reset();self.anchor_hp=self.hp()
        return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--bc-run',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--game-template',type=Path,required=True)
    p.add_argument('--branch-provider',type=Path,required=True)
    p.add_argument('--provider-sha256',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=20261026)
    args=p.parse_args()
    import psutil
    if any((p.info['name'] or '').lower()=='th123.exe' for p in psutil.process_iter(['name'])):
        raise RuntimeError('Live game process: no deployment until ownership is clear')
    provider=args.branch_provider.resolve()
    if not provider.is_relative_to(ROOT) or sha256(provider)!=args.provider_sha256.lower():
        raise RuntimeError('Explicit verified project-local branch provider required')
    bc_report=read_json(args.bc_run/'report.json')
    if bc_report['status']!='PASS_BOUNDED_EVENT_BC' or bc_report.get('schema')!=SCHEMA:
        raise ValueError('Current versioned BC verification must pass first')
    data=read_json(args.dataset/'dataset.json');entries=data['games']
    candidates=[]
    for entry in entries:
        if entry['split']!='train':continue
        labels=read_json(args.dataset/entry['labels'])
        if sha256(args.dataset/entry['labels'])!=entry['labels_sha256']:raise ValueError('Labels changed')
        candidates.extend((entry,x) for x in labels['labels'] if x['group'] in ('attack','attack_followup') and x['frame']>=180)
    if not candidates:raise ValueError('No verified non-test training anchor')
    off_grid=[c for c in candidates if c[1]['frame']%4]
    entry,label=min(off_grid or candidates,key=lambda pair:(pair[0]['number'],pair[1]['frame']))
    source=load_game(ROOT,entry['game'])
    node=dict(node_id='event-bc-'+label['attack_root'],game_id=source['game_id'],frame=label['frame'],
              category=label['group'],split='train',seat=label['seat'],lstm_initialization='zero')
    out=fresh(args.output);private_game(args.game_template,out/'game')
    private_provider=out/'branch-provider.dll';shutil.copy2(provider,private_provider)
    for key in ('SOKURL_FAST_RESET_PROVIDER','SOKURL_ISOLATED_GAME_ROOT'):os.environ.pop(key,None)
    os.environ.update(SOKURL_GAME_DIR=str(out/'game'),SOKURL_ANIMATION_PLAYERS_ONLY='1',
        SOKURL_COMPACT_OBSERVATION='0',SOKURL_COMBAT_PROVENANCE_V10='1',
        SOKURL_BRANCH_CONTINUATION='1',SOKURL_FAST_RESET_PROVIDER=str(private_provider),TEMP=str(out),TMP=str(out))
    cfg=prepare_config(args.config,out);cfg['runtime']['game_directory']=str(out/'game')
    cfg['episode']['max_frames']=2147483647;torch.set_num_threads(1)
    OmegaConf.save(OmegaConf.create(cfg),out/'effective.yaml')
    dll=out/'game/modules/SokuRLBridge/SokuRLBridge.dll';dll_hash=sha256(dll)
    original_exe=sha256(ROOT/'th123_jp/th123.exe')
    report=dict(status='RUNNING',identity=pin_identity(out),node=node,cases=[],teacher_queries=0,
        branch_provider=dict(source=str(provider),private_copy=str(private_provider),sha256=sha256(private_provider)),
        demonstration_rollout_reuse=False,imitation_loss_during_ppo=0,
        budget='One256decision/seat rollout per arm:1024physical nativeF, two independent student LSTMs',
        bc_run=str(args.bc_run.resolve()),bc_report_sha256=sha256(args.bc_run/'report.json'))
    begin=time.perf_counter()
    try:
        pkg=package(args.config)
        with game_view(cfg,out,'local-compare',args.seed,num_envs=1) as (raw,interface,backend):
            raw.reset();learning=raw.env
            for arm,checkpoint in (('scratch',args.bc_run/'initial.zip'),('bc_init',args.bc_run/'best.zip')):
                view=AuditedLocalPool(learning,pkg,{source['game_id']:source},[node],
                    mode='dual',length=128,seed=args.seed,branch_reuse=True)
                # Recheck the current approved DLL's branch continuation before
                # sampling student trajectories; a matching vector alone is insufficient.
                suffixes=[]
                for repeat in range(2):
                    view.reset();rows=[]
                    if digest(projection(decode_shared(view.current[AGENTS[0]],schema=SHARED)))!=source['references'][node['frame']]['digest']:
                        raise RuntimeError('Restored anchor projection mismatch')
                    for f in range(node['frame'],node['frame']+16):
                        result=step_native_commands(learning,{0:dict(zip(AGENTS,source['records'][f]['proposed']))})
                        observed=projection(decode_shared(result[0][0][AGENTS[0]],schema=SHARED))
                        if digest(observed)!=source['references'][f+1]['digest']:
                            atomic_json(out/'branch-failure.json',dict(arm=arm,repeat=repeat,frame=f+1,
                                expected=source['references'][f+1]['projection'],actual=observed))
                            raise RuntimeError('Native branch suffix projection mismatch')
                        events=copy.deepcopy(result[4][0][AGENTS[0]]['native_combat_events'])
                        for e in events:e.pop('segment',None)
                        rows.append(dict(state_digest=digest(observed),events=events,
                            rewards=[result[1][0][a] for a in AGENTS]))
                    suffixes.append(rows)
                if suffixes[0]!=suffixes[1]:
                    atomic_json(out/'branch-failure.json',dict(arm=arm,first=suffixes[0],second=suffixes[1]))
                    raise RuntimeError('Native branch event/reward repeatability failed')
                model=Action63RecurrentPPO.load(checkpoint,env=view,device='cpu')
                if model.n_steps!=256 or model.n_epochs!=4 or model.gamma!=1:
                    raise RuntimeError('Unexpected trained checkpoint PPO contract')
                model.set_logger(configure(str(out/arm),['csv']))
                model.set_random_seed(args.seed);initial=parameter_hash(model.policy)
                pid_before=backend.request('status',[0])[0]['pid']
                old_rollouts=model.num_timesteps;old_updates=model._n_updates;t=time.perf_counter()
                model.learn(model.n_steps*view.num_envs,callback=NativeDurationCallback(),reset_num_timesteps=True)
                final=parameter_hash(model.policy)
                pid_after=backend.request('status',[0])[0]['pid']
                if pid_before!=pid_after:raise RuntimeError('Game restarted during native branch PPO')
                if final==initial or len(view.telemetry)!=8 or model.num_timesteps!=512:
                    raise RuntimeError('Incomplete on-policy PPO cycle')
                if any(x['method']!='NATIVE_BRANCH' for x in view.restores[1:]):
                    raise RuntimeError('Unexpected prefix replay during local window reset')
                if any(x['prefix_frames'] for x in view.restores[1:]):
                    raise RuntimeError('Fast branch restored by prefix instead')
                model.save(out/(arm+'-final'))
                result=dict(arm=arm,initial_checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),
                    initial_parameter_hash=initial,final_parameter_hash=final,
                    student_decisions=model.num_timesteps,physical_native_frames=view.physical_frames,
                    ppo_epoch_updates=model._n_updates-old_updates,seconds=time.perf_counter()-t,
                    game_pid_before=pid_before,game_pid_after=pid_after,
                    restores=view.restores,windows=view.windows,telemetry=view.telemetry,
                    initial_ppo_steps=old_rollouts,teacher_actions_in_rollout=False,
                    branch_suffix_verification='PASS_TWO16F_SUFFIXES_STATE_EVENTS_REWARD',
                    lstm_state='zero at each local-window start; separate per seat',
                    bootstrap='TimeLimit.truncated + terminal_observation and actual native durations')
                report['cases'].append(result);atomic_json(out/'report.json',report)
                print(arm,result['student_decisions'],result['physical_native_frames'],result['seconds'],flush=True)
            report['status']='PASS_MATCHED_LOCAL_PPO_PLUMBING_NOT_STRENGTH_EVALUATION'
    except Exception as error:
        report.update(status='BLOCKED',error=repr(error));raise
    finally:
        report.update(seconds=time.perf_counter()-begin,private_dll_restored=sha256(dll)==dll_hash,
                      original_exe_unchanged=sha256(ROOT/'th123_jp/th123.exe')==original_exe)
        atomic_json(out/'report.json',report)
        if not report['private_dll_restored'] or not report['original_exe_unchanged']:
            raise RuntimeError('Runtime restoration or protected EXE verification failed')


if __name__=='__main__':main()
