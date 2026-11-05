"""Bounded stage1: mirror sources, prefix parity and one-way takeovers."""
import argparse
from collections import Counter
import copy
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import time
import numpy as np
import torch
from omegaconf import OmegaConf

from train_takeover import game_view
from collect_cross_teaching import collect_episode
from soku_rl.env.encoding import AGENTS,decode_action
from soku_rl.env.observation.shared_native import SCHEMA,PUBLIC_FEATURES,decode_shared
from soku_rl.policy.god.package import ScriptPackage
from soku_rl.rl.cross_teaching import OriginalGodPolicy,step_native_commands
from soku_rl.rl.state_pool import SCHEMA as POOL_SCHEMA,projection,digest,candidates,select_nodes,verification_nodes
from soku_rl.rl.state_pool_runtime import restore_prefix,verify_suffix
from soku_rl.rl.danger_tokens import DangerBuilder,DangerLayout
from soku_rl.rl.action63 import Action63Controller
from soku_rl.rl.intent_commands import control_state
from soku_rl.policy.god.command_intents import SourceCommandCompiler
from soku_rl.rl.recurrent_action63 import RecurrentAction63Policy,recurrent_policy_kwargs
from gymnasium import spaces

ROOT=Path(__file__).resolve().parents[2]


def load_pickle(path):
    with gzip.open(path,'rb') as f:return pickle.load(f)


def dump_pickle(path,value):
    with gzip.open(path,'wb') as f:pickle.dump(value,f,protocol=5)


def prepare_config(path,out):
    cfg=OmegaConf.to_container(OmegaConf.load(path),resolve=True)
    cfg['num_envs']=1;cfg['output']=str(out)
    cfg['algorithm']['matchups']['learner']['character']=1
    cfg['algorithm']['opponents'][0]['setup']['character']=1
    for seat in ('player_0','player_1'):cfg['episode']['match'][seat]['character']=1
    cfg['runtime']['fresh_reset']=True
    cfg['runtime']['command']=[str(ROOT/'.venv/python.exe'),'-B',str(ROOT/'rl/tools/rollout_worker.py')]
    reward=cfg['episode']['combat_reward']
    for key in ('damage_goal_win','damage_goal_milestone','damage_goal_second_milestone'):reward[key]=None
    # Source collection is a full game. Local windows must not receive the
    # old episode timeout win/loss; phase2 will bootstrap its own truncation.
    cfg['episode']['max_frames']=7200
    return cfg


def takeover(learning,observations,actors,segment,package,*,mode,seat=0,length=128,seed=17):
    torch.manual_seed(seed)
    policy=RecurrentAction63Policy(spaces.Box(-np.inf,np.inf,(1481,),np.float32),
        spaces.Discrete(63),lambda _:3e-5,**recurrent_policy_kwargs())
    policy.set_training_mode(False)
    builders=[DangerBuilder(DangerLayout(0,combat_state=True,current_only=True)) for _ in (0,1)]
    controllers=[Action63Controller(SourceCommandCompiler(package),audit_feedback=True) for _ in (0,1)]
    memory=[None,None];starts=[True,True];counts=Counter();rewards=np.zeros(2);actions=[]
    # All teacher prefixes are now discarded on controlled sides. No teacher
    # coroutine is resumed there, regardless of uncompleted old input motion.
    controlled=(0,1) if mode=='dual' else (seat,)
    start=time.perf_counter();advanced=0
    while advanced<length:
        selected={}
        for s in controlled:
            native=decode_shared(observations[AGENTS[s]],schema=SCHEMA)
            feature=builders[s].build(observations[AGENTS[s]][:PUBLIC_FEATURES],native,
                segment=segment,control=controllers[s].context())
            choice,memory[s]=policy.predict(feature,state=memory[s],episode_start=np.asarray([starts[s]]),deterministic=False)
            starts[s]=False;choice=int(choice)
            controllers[s].select(choice,dict(control_state(observations[AGENTS[s]],segment),character=1))
            selected[s]=choice;counts[f'decisions_{s}']+=1
        actions.append(selected)
        for _ in range(min(4,length-advanced)):
            commands=[]
            for s in (0,1):
                if s in controlled:commands.append(controllers[s].tick(control_state(observations[AGENTS[s]],segment)))
                else:commands.append(actors[s].act(observations[AGENTS[s]]).command)
            result=step_native_commands(learning,{0:dict(zip(AGENTS,commands))});observations=result[0][0]
            advanced+=1
            rewards+=np.asarray([result[1][0][a] for a in AGENTS])
            events=result[4][0][AGENTS[0]]['native_combat_events']
            for s in controlled:controllers[s].observe(events,s,control_state(observations[AGENTS[s]],segment))
            if any(result[2][0].values()) or any(result[3][0].values()):break
        if any(result[2][0].values()) or any(result[3][0].values()):break
    return dict(mode=mode,controlled=list(controlled),native_frames=advanced,counts=dict(counts),
        seconds=time.perf_counter()-start,reward=rewards.tolist(),actions=actions,
        hp=[decode_shared(observations[a],schema=SCHEMA).players[0]['hp'] for a in AGENTS],
        terminated=any(result[2][0].values()),truncated=not any(result[2][0].values()),
        parameters_updated=False,teacher_controls_student=False,lstm_initialization='zero_per_side',
        warning='Stage1 execution only. No PPO buffer; phase2 must bootstrap the local window truncation.')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--pool',type=Path,help='Existing pilot pool directory for verification only')
    parser.add_argument('--verify-nodes',type=int,default=3)
    parser.add_argument('--takeovers',type=int,default=0)
    parser.add_argument('--prefix-mode',choices=('teacher_audit','recorded'),default='teacher_audit',
        help='Recorded mode restores game state without running Lua; audit mode also checks both teachers')
    args=parser.parse_args();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs'):raise ValueError('Fresh project-local output required')
    if not 0<=args.verify_nodes<=100 or not 0<=args.takeovers<=4:raise ValueError('Bounded stage1 quota required')
    out.mkdir(parents=True);cfg=prepare_config(args.config,out)
    torch.set_num_threads(1)
    OmegaConf.save(OmegaConf.create(cfg),out/'effective.yaml')
    spec=cfg['rl']['kickstarting']['teacher'];package=ScriptPackage(ROOT/spec['package'],ROOT/spec['api_source'])
    report=dict(status='RUNNING',schema=POOL_SCHEMA,restores=[],takeovers=[],no_training=True,
        prefix_mode=args.prefix_mode)
    started=time.perf_counter()
    try:
        with game_view(cfg,out,'pool',20261025,num_envs=1) as session:
            raw,interface,backend=session;learning=raw.env
            if args.pool:
                root=args.pool.resolve();pool=json.loads((root/'pool.json').read_text())
            else:
                root=out;games=[];all_nodes=[]
                for index,split in enumerate(('train','validation')):
                    game_id=f'marisa-mirror-{index:02d}';folder=out/game_id;references=[]
                    def capture(row,observations,current):
                        value=projection(current[0]);references.append(dict(frame=int(current[0].world['frame']),digest=digest(value),projection=value))
                    seed=20261025+index*100
                    result=collect_episode(cfg,folder,frames=7200,seed=seed,package=package,
                        layout=DangerLayout(0,combat_state=True,current_only=True),session=session,
                        source_intents=True,on_native_frame=capture)
                    records=load_pickle(folder/'frames.pkl.gz')
                    assert len(references)==len(records)+1 and result['characters']==[1,1]
                    dump_pickle(folder/'references.pkl.gz',references)
                    game=dict(game_id=game_id,path=game_id,god_seed=seed,
                        world_seed=raw.episode_context[0]['world_seed'],split=split,
                        frames=len(records),terminal=result.get('terminal_info'),
                        input_sha256=hashlib.sha256((folder/'frames.pkl.gz').read_bytes()).hexdigest(),
                        reference_sha256=hashlib.sha256((folder/'references.pkl.gz').read_bytes()).hexdigest())
                    games.append(game);all_nodes.extend(candidates(records,game_id,split))
                nodes=select_nodes(all_nodes,100)
                pool=dict(schema=POOL_SCHEMA,games=games,nodes=nodes,
                    candidate_count=len(all_nodes),teacher_identity=package.fingerprint,
                    restore='Original initial seed plus recorded native-frame submitted commands; optional Lua audit or continuing-opponent reconstruction.',
                    split='Whole source games; validation nodes never used for training',
                    pool_sampling='Stage1 availability-balanced strata, not final50/25/15/10 training ratio')
                (out/'pool.json').write_text(json.dumps(pool,indent=2),encoding='utf-8')
            # Initialize the exact mirror matchup before using direct learning.reset.
            raw.seed(20261025);raw.reset()
            games={}
            for game in pool['games']:
                folder=root/game['path']
                for name,key in [('frames.pkl.gz','input_sha256'),('references.pkl.gz','reference_sha256')]:
                    if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=game[key]:raise RuntimeError('Pool source hash mismatch')
                games[game['game_id']]=dict(game,records=load_pickle(folder/'frames.pkl.gz'),references=load_pickle(folder/'references.pkl.gz'))
            nodes=sorted(pool['nodes'],key=lambda n:(n['frame'],n['game_id']))
            selected=verification_nodes(nodes,args.verify_nodes) if args.verify_nodes else []
            for node in selected:
                game=games[node['game_id']];row=dict(node_id=node['node_id'],frame=node['frame'],game_id=node['game_id'])
                try:
                    obs,actors,segment=restore_prefix(learning,game,node,package,row,
                        teacher_seats=() if args.prefix_mode=='recorded' else (0,1))
                    row.update(status='PASS',suffix_frames=verify_suffix(learning,obs,actors,game,node),
                        suffix_lua_seats=[s for s in (0,1) if actors[s] is not None])
                except Exception as error:
                    row.update(status='FAIL',error=repr(error));report['restores'].append(row);raise
                report['restores'].append(row)
                with (out/'restore-progress.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                print(json.dumps(row),flush=True)
            for i in range(args.takeovers):
                node=nodes[len(nodes)//2];game=games[node['game_id']];row=dict(node_id=node['node_id'])
                mode,seat=(('dual',0),('fixed_teacher',0),('dual',0),('fixed_teacher',1))[i]
                obs,actors,segment=restore_prefix(learning,game,node,package,row,
                    teacher_seats=() if mode=='dual' else (1-seat,))
                result=takeover(learning,obs,actors,segment,package,mode=mode,seat=seat,length=128,seed=17+i)
                report['takeovers'].append(dict(row,**result))
            coverage={node['node_id'] for node in nodes for row in report['restores']
                if row['status']=='PASS' and node['game_id']==row['game_id'] and node['frame']<=row['prefix_frames']}
            report.update(status='PASS_STAGE1_PREFIX_AND_TAKEOVER' if args.takeovers else 'PASS_STAGE1_PREFIX_SUBSET',
                pool=str(root/'pool.json'),pool_nodes=len(pool['nodes']),
                independent_endpoint_restores=len(report['restores']),
                node_projection_coverage=len(coverage),all_node_projections_verified=len(coverage)==len(nodes),
                coverage_note='Every native frame paused+checked in each restored prefix; NOT independent takeover tests at all100nodes.')
    except Exception as error:
        report.update(status='BLOCKED',error=repr(error));raise
    finally:
        report['wall_seconds']=time.perf_counter()-started
        (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':main()
