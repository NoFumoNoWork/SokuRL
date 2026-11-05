"""Bounded GodAI source collection; no student learning or snapshot portability claim."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import torch
from omegaconf import OmegaConf
from train_takeover import game_view
from collect_cross_teaching import collect_episode
from pilot_state_pool import prepare_config,load_pickle,dump_pickle
from soku_rl.policy.god.package import ScriptPackage
from soku_rl.rl.danger_tokens import DangerLayout
from soku_rl.rl.state_pool import SCHEMA,projection,digest,candidates,select_nodes

ROOT=Path(__file__).resolve().parents[2]


def collect(cfg,out,package,*,count,seed):
    summary=dict(status='RUNNING',target_games=count,completed_games=0,native_frames=0,
        nodes=0,ko_games=0,frame_cap_games=0,teacher_identity=package.fingerprint,
        student_updates=0,world_seed_base=seed,game_seed_stride=1009,
        snapshot_contract='Persistent inputs/references/nodes; cold reconstruction once, then one live native anchor per process. Not portable snapshot files.',
        rl_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        platform_sha=subprocess.check_output(['git','rev-parse','platform'],cwd=ROOT,text=True).strip(),
        dirty=True,source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),ROOT/'platform/native/SokuRLBridge/SokuRLBridge.cpp',ROOT/'platform/native/SokuRLBridge/CombatCapture.cpp',
             ROOT/'platform/native/SokuRLBridge/CombatCapture.hpp',ROOT/'platform/src/sokurl_platform/batch.py',
             ROOT/'rl/tools/game_runtime/observation.py',ROOT/'rl/tools/rollout_worker.py',
             ROOT/'rl/src/soku_rl/env/worker_pipe.py',ROOT/'rl/src/soku_rl/env/vector_env.py',
             ROOT/'rl/src/soku_rl/env/wrappers/learning.py',ROOT/'rl/src/soku_rl/rl/state_pool_runtime.py',
             ROOT/'rl/src/soku_rl/rl/state_pool.py',ROOT/'rl/src/soku_rl/rl/pool_env.py',
             ROOT/'rl/tools/collect_cross_teaching.py',ROOT/'rl/tools/pilot_state_pool.py']},
        bridge_dll_sha256=hashlib.sha256((Path(cfg['runtime']['game_directory'])/'modules/SokuRLBridge/SokuRLBridge.dll').read_bytes()).hexdigest())
    for name,expected in summary['source_hashes'].items():
        target=out/'source-identity'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/name,target)
        if hashlib.sha256(target.read_bytes()).hexdigest()!=expected:raise RuntimeError('Source identity backup mismatch')
    def save():(out/'progress.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    start=time.perf_counter();save();games=[];nodes=[]
    # Source generation does not require an active live checkpoint. Only local
    # student reuse loads the heap-retaining provider, after a chosen cold restore.
    os.environ.pop('SOKURL_FAST_RESET_PROVIDER',None)
    try:
        with game_view(cfg,out,'sources',seed,num_envs=1) as session:
            for index in range(count):
                if shutil.disk_usage(ROOT).free<4*1024**3:raise RuntimeError('Disk reserve below4GiB; collection stopped')
                game_id=f'marisa-mirror-{index:04d}';folder=out/game_id;references=[]
                split='validation' if index%10==9 else 'train'
                def capture(row,observations,current):
                    value=projection(current[0]);references.append(dict(frame=int(current[0].world['frame']),digest=digest(value),projection=value))
                current_seed=seed+index*1009
                result=collect_episode(cfg,folder,frames=cfg['episode']['max_frames'],seed=current_seed,
                    package=package,layout=DangerLayout(0,combat_state=True,current_only=True),
                    session=session,source_intents=True,on_native_frame=capture)
                records=load_pickle(folder/'frames.pkl.gz')
                if len(references)!=len(records)+1 or result['characters']!=[1,1]:raise RuntimeError('Source alignment/mirror mismatch')
                dump_pickle(folder/'references.pkl.gz',references)
                game=dict(game_id=game_id,path=game_id,god_seed=current_seed,
                    world_seed=session[0].episode_context[0]['world_seed'],split=split,frames=len(records),
                    terminal=result.get('terminal_info'),
                    input_sha256=hashlib.sha256((folder/'frames.pkl.gz').read_bytes()).hexdigest(),
                    reference_sha256=hashlib.sha256((folder/'references.pkl.gz').read_bytes()).hexdigest())
                available=candidates(records,game_id,split)
                quota=min(100,len({(n['game_id'],n['frame']) for n in available}))
                selected=select_nodes(available,quota,seed=current_seed) if quota else []
                (folder/'pool-game.json').write_text(json.dumps(dict(game=game,nodes=selected),indent=2),encoding='utf-8')
                games.append(game);nodes.extend(selected)
                with (out/'games.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(game)+'\n')
                summary['completed_games']+=1;summary['native_frames']+=len(records);summary['nodes']+=len(selected)
                terminal=result.get('terminal_info') or {}
                summary['ko_games']+=int(bool(terminal.get('terminated')))
                summary['frame_cap_games']+=int(bool(terminal.get('truncated')))
                summary.update(seconds=time.perf_counter()-start,last_game=game_id,
                    categories=dict(Counter(n['category'] for n in nodes)))
                save()
                print(json.dumps({k:summary[k] for k in ('completed_games','native_frames','nodes','seconds')}),flush=True)
        (out/'pool.json').write_text(json.dumps(dict(schema=SCHEMA,games=games,nodes=nodes,
            teacher_identity=package.fingerprint,restore=summary['snapshot_contract']),indent=2),encoding='utf-8')
        summary['status']='PASS_SOURCE_GAME_QUOTA'
    except Exception as error:
        summary.update(status='BLOCKED',error=repr(error));raise
    finally:
        summary['seconds']=time.perf_counter()-start;save()


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--acceptance',type=Path,required=True)
    p.add_argument('--games',type=int,required=True);p.add_argument('--seed',type=int,default=20261026)
    args=p.parse_args();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs'):raise ValueError('Fresh project-local output required')
    if not 1<=args.games<=1000 or not 0<=args.seed+args.games*1009<0xFFFFFFFF:raise ValueError('Bounded source budget/uint32seeds required')
    acceptance=json.loads(args.acceptance.read_text())
    if acceptance.get('status')!='PASS_TRAINING_BRANCH_CONTINUATION':raise RuntimeError('Training branch gate not passed')
    estimate=7*1024**2*args.games
    if shutil.disk_usage(ROOT).free<2*estimate+4*1024**3:raise RuntimeError('Insufficient conservative disk reserve')
    out.mkdir(parents=True);torch.set_num_threads(1)
    cfg=prepare_config(args.config,out);OmegaConf.save(OmegaConf.create(cfg),out/'effective.yaml')
    spec=cfg['rl']['kickstarting']['teacher'];package=ScriptPackage(ROOT/spec['package'],ROOT/spec['api_source'])
    (out/'acceptance.json').write_text(json.dumps(dict(path=str(args.acceptance.resolve()),
        sha256=hashlib.sha256(args.acceptance.read_bytes()).hexdigest(),projected_bytes=estimate),indent=2),encoding='utf-8')
    collect(cfg,out,package,count=args.games,seed=args.seed)


if __name__=='__main__':main()
