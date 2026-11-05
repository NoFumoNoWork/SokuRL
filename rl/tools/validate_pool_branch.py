"""Actual animation/counter/reward pipeline branch restoration acceptance."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from stable_baselines3.common.logger import configure
from train_takeover import game_view
from pilot_state_pool import prepare_config,load_pickle
from soku_rl.policy.god.package import ScriptPackage
from soku_rl.env.encoding import AGENTS,encode_action
from soku_rl.rl.state_pool_runtime import restore_prefix
from soku_rl.rl.cross_teaching import step_native_commands
from soku_rl.rl.pool_env import LocalPoolVecEnv
from soku_rl.rl.recurrent_action63 import Action63RecurrentPPO,RecurrentAction63Policy,recurrent_policy_kwargs
from soku_rl.rl.frame_decisions import NativeDurationCallback
from soku_rl.rl.ppo import parameter_hash

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True)
    p.add_argument('--pool',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();out=args.output.resolve();root=args.pool.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs'):raise ValueError('Fresh local output required')
    if os.environ.get('SOKURL_BRANCH_CONTINUATION')!='1':raise RuntimeError('Explicit branch continuation required')
    out.mkdir(parents=True);cfg=prepare_config(args.config,out);torch.set_num_threads(1)
    if not cfg['runtime']['native_input_counters'] or not cfg['runtime']['combat_events']:
        raise RuntimeError('Acceptance requires actual counter and combat pipeline')
    spec=cfg['rl']['kickstarting']['teacher'];package=ScriptPackage(ROOT/spec['package'],ROOT/spec['api_source'])
    pool=json.loads((root/'pool.json').read_text());game=pool['games'][0];folder=root/game['path']
    for name,key in [('frames.pkl.gz','input_sha256'),('references.pkl.gz','reference_sha256')]:
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=game[key]:raise RuntimeError('Source identity mismatch')
    game=dict(game,records=load_pickle(folder/'frames.pkl.gz'),references=load_pickle(folder/'references.pkl.gz'))
    if game['split']!='train':raise RuntimeError('Validation source cannot become training smoke data')
    node=dict(game_id=game['game_id'],frame=608,split='train',node_id='diagnostic-anchor-608',
        category='projectile_attack_context',source='Previously validated native checkpoint anchor')
    report=dict(status='RUNNING',anchor=node,cycles=[],no_teacher_queries=True,ppo={})
    def save():(out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    def suffix(learning,alternate=False):
        rows=[]
        for f in range(608,736):
            commands=game['records'][f]['proposed'] if not alternate else [encode_action((-1,0,0,0,0,0,0,0)),encode_action((1,0,0,0,0,0,0,0))]
            result=step_native_commands(learning,{0:dict(zip(AGENTS,commands))})
            if any(result[2][0].values()) or any(result[3][0].values()):raise RuntimeError('Unexpected source suffix terminal')
            info=result[4][0][AGENTS[0]];events=copy.deepcopy(info['native_combat_events'])
            for e in events:e.pop('segment',None)
            rows.append(dict(observations=[result[0][0][a].copy() for a in AGENTS],
                rewards=[result[1][0][a] for a in AGENTS],events=events,
                parts=[result[4][0][a]['combat_reward_parts'] for a in AGENTS]))
        return rows
    def equal(a,b):
        for i,(r,s) in enumerate(zip(a,b)):
            mismatches={}
            for seat,(x,y) in enumerate(zip(r['observations'],s['observations'])):
                indices=np.flatnonzero(x!=y)
                if len(indices):mismatches[f'observation_{seat}']=[dict(index=int(j),expected=float(x[j]),actual=float(y[j])) for j in indices[:16]]
            for key in ('rewards','events','parts'):
                if r[key]!=s[key]:mismatches[key]=dict(expected=r[key],actual=s[key])
            if mismatches:
                report['last_comparison_difference']=dict(frame=609+i,fields=mismatches)
                save();return False
        return True
    started=time.perf_counter();save()
    try:
        with game_view(cfg,out,'branch',20261025,num_envs=1) as (raw,interface,backend):
            raw.reset();learning=raw.env;row={}
            obs,_,segment=restore_prefix(learning,game,node,package,row,teacher_seats=())
            report['initial_restore']=row
            t=time.perf_counter();report['capture']=learning.save_branch(0)
            report['capture_seconds']=time.perf_counter()-t
            reference=suffix(learning)
            hits=[e for r in reference for e in r['events'] if e['kind']=='HIT_RESOLUTION' and e['source_instance']>2]
            if not hits:raise RuntimeError('Chosen suffix must test restored projectile contact lineage')
            report['projectile_hits']=hits
            for i in range(3):
                t=time.perf_counter();current,infos=learning.restore_branch(0)
                seconds=time.perf_counter()-t
                if not all(np.array_equal(obs[a],current[a]) for a in AGENTS):raise RuntimeError('Anchor observation mismatch')
                if not equal(reference,suffix(learning)):raise RuntimeError('Suffix observation/reward/contact mismatch')
                report['cycles'].append(dict(cycle=i,restore_seconds=seconds,status='PASS',segment=infos[AGENTS[0]]['segment']))
                save()
            learning.restore_branch(0)
            if equal(reference,suffix(learning,True)):raise RuntimeError('Alternate student inputs had no effect')
            report['alternate_control_difference']=report.pop('last_comparison_difference')
            learning.restore_branch(0)
            if not equal(reference,suffix(learning)):raise RuntimeError('Suffix after alternate did not reproduce')
            report['alternate_branch']='PASS'
            view=LocalPoolVecEnv(learning,package,{game['game_id']:game},[node],mode='dual',length=128,branch_reuse=True)
            model=Action63RecurrentPPO(RecurrentAction63Policy,view,device='cpu',seed=1337,
                learning_rate=3e-5,n_steps=32,batch_size=32,n_epochs=1,gamma=1,gae_lambda=.99,
                ent_coef=.01,policy_kwargs=recurrent_policy_kwargs())
            model.set_logger(configure(str(out/'ppo'),['csv']))
            before=parameter_hash(model.policy);t=time.perf_counter()
            model.learn(64,callback=NativeDurationCallback())
            if before==parameter_hash(model.policy) or len(view.windows)!=1:raise RuntimeError('PPO update missing')
            if view.restores[-1]['method']!='NATIVE_BRANCH' or view.restores[-1]['prefix_frames']!=0:
                raise RuntimeError('Local PPO reset unexpectedly replayed prefix')
            report['ppo']=dict(status='PASS',seconds=time.perf_counter()-t,physical_frames=view.physical_frames,
                student_decisions=model.num_timesteps,restores=view.restores,windows=view.windows,
                initial_parameters=before,final_parameters=parameter_hash(model.policy))
            model.save(out/'branch-smoke')
            report['status']='PASS_TRAINING_BRANCH_CONTINUATION'
    except Exception as error:
        report.update(status='BLOCKED',error=repr(error));raise
    finally:
        report['wall_seconds']=time.perf_counter()-started;save()


if __name__=='__main__':main()
