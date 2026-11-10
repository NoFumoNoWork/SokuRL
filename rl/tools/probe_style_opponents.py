"""Bounded frozen-policy validation of opt-in tactical and passive Lua opponents."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from omegaconf import OmegaConf

from event_bc import private_game,package
from finetune_event_choice import native_view
from soku_rl.env.match import PlayerSetup
from soku_rl.rl.factual_history_ppo import FactualHistoryPPO,FactualHistoryView
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.settlement_labels import sha256
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.style_opponents import PROFILES,StyleOpponent
from soku_rl.rl.passive_opponents import PASSIVE_PROFILES,PassiveOpponent
from soku_rl.env.observation.shared_native import decode_shared,SCHEMA


ROOT=Path(__file__).resolve().parents[2]
ALL_PROFILES={**PROFILES,**PASSIVE_PROFILES}


def opponent_factory(name):
    return PassiveOpponent(name) if name in PASSIVE_PROFILES else StyleOpponent(name)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--environment',type=Path)
    p.add_argument('--template',type=Path,default=ROOT/'rl/runs/post-reboot-startup-20261101/game')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--profiles',nargs='+',choices=list(ALL_PROFILES),default=list(PROFILES))
    p.add_argument('--frames',type=int,default=768)
    p.add_argument('--weather',choices=['clear','typhoon'],default='clear')
    p.add_argument('--seed',type=int,default=202611090)
    p.add_argument('--bridge',type=Path,help='Existing verified private-runtime Bridge override')
    args=p.parse_args()
    out=args.output.resolve()
    if out.exists() or not out.is_relative_to(Path('P:/SokuRL/runs').resolve()):p.error('fresh P:/SokuRL/runs output required')
    if not 64<=args.frames<=7200 or args.frames%4:p.error('frames must be a multiple of4 in64..7200')
    out.mkdir(parents=True)
    for name in ['TEMP','TMP','TORCH_HOME','MPLCONFIGDIR','CUDA_CACHE_PATH']:
        folder=out/name;folder.mkdir();os.environ[name]=str(folder)
    checkpoint=args.checkpoint.resolve(strict=True);source_sha=sha256(checkpoint)
    cfg=OmegaConf.to_container(OmegaConf.load(args.environment or checkpoint.parent/'environment.yaml'),resolve=True)
    cfg['runtime']['game_directory']=str(out/'game');cfg['output']=str(out)
    cfg['runtime']['fresh_reset']=False
    cfg['runtime']['fixed_weather']=args.weather
    os.environ.update(SOKURL_GAME_DIR=str(out/'game'),SOKURL_ANIMATION_PLAYERS_ONLY='1',
        SOKURL_COMPACT_OBSERVATION='0',SOKURL_COMBAT_PROVENANCE_V10='1',SOKURL_WEATHER_HP_AUDIT='1')
    for name in ['SOKURL_FAST_RESET_PROVIDER','SOKURL_FRESH_RESET']:os.environ.pop(name,None)
    torch.set_num_threads(1)
    model=FactualHistoryPPO.load(checkpoint,device='cpu');model.policy.set_training_mode(False)
    before=parameter_hash(model.policy);counters=(model.num_timesteps,model._n_updates)
    OmegaConf.save(OmegaConf.create(cfg),out/'environment.yaml')
    report=dict(status='PREPARING',checkpoint=str(checkpoint),checkpoint_sha256=source_sha,frames_per_case=args.frames,
        weather=args.weather,profiles=[opponent_factory(n).identity() for n in args.profiles],cases=[],training_updates=0,
        scope='bounded original-engine execution/style validation, not full-game strength evaluation')
    atomic_json(out/'report.json',report)
    private_game(args.template,out/'game',bridge=args.bridge)
    dll=out/'game/modules/SokuRLBridge/SokuRLBridge.dll';dll_hash=sha256(dll)
    scripts=package(args.environment or checkpoint.parent/'environment.yaml')
    try:
        with native_view(cfg,out,'style_probe',args.seed,1,scripts) as (raw,base,backend):
            raw.auto_reset=False
            view=FactualHistoryView(base)
            for name in args.profiles:
                opponent=opponent_factory(name)
                raw.opponents=[opponent];raw.probabilities=np.asarray([1.]);raw.setups=[PlayerSetup(1,0,0)]
                for seat in (0,1):
                    raw.player=seat;raw.rng=np.random.default_rng(args.seed^0x51A7)
                    view.seed(args.seed);obs=view.reset()
                    actor=raw.actors[0];memory=None;starts=np.ones(1,bool);counts=Counter();start=time.perf_counter();info=None
                    geometry=dict(frames=0,distance_sum=0.,close_frames=0,far_frames=0,native_graze_frames=0)
                    original_act=actor.act
                    def observe_act(observation,_act=original_act,_geometry=geometry):
                        native=decode_shared(observation,schema=SCHEMA)
                        own,enemy=native.players
                        distance=abs(own['x']-enemy['x'])
                        _geometry['frames']+=1;_geometry['distance_sum']+=distance
                        _geometry['close_frames']+=int(distance<180)
                        _geometry['far_frames']+=int(distance>=500)
                        _geometry['native_graze_frames']+=int(bool(int(own['fflags'])&1024))
                        return _act(observation)
                    actor.act=observe_act
                    for decision in range(args.frames//4):
                        actions,memory=model.predict(obs,state=memory,episode_start=starts,deterministic=True)
                        counts[int(actions[0])]+=1
                        obs,_,dones,infos=view.step(actions);info=infos[0];starts=dones
                        if dones[0]:break
                    record=dict(profile=name,seat=seat,world_seed=args.seed,opponent_seed=raw.episode_context[0]['opponent_seed'],
                        frame=int(info['frame']),hp=list(info['hp']),decisions=sum(counts.values()),actions=dict(counts),
                        boundary='native_terminal' if bool(starts[0]) else 'probe_cutoff',seconds=time.perf_counter()-start,
                        style=actor.report(),native_metrics=info.get('combat_metrics'),
                        reward_parts=info.get('combat_reward_summary'),outcome=info.get('outcome'),geometry=geometry)
                    geometry['mean_distance']=geometry['distance_sum']/geometry['frames']
                    if actor.frames!=int(info['frame']):raise RuntimeError('Opponent did not consume every native frame')
                    report['cases'].append(record);report.update(status='RUNNING',runtime_identity=backend.identity)
                    atomic_json(out/'report.json',report)
                    print(name,'seat',seat,'frames',record['frame'],'phases',list(record['style']['phase_frames']),flush=True)
        if before!=parameter_hash(model.policy) or counters!=(model.num_timesteps,model._n_updates):raise RuntimeError('Frozen model changed')
        if sha256(checkpoint)!=source_sha or sha256(dll)!=dll_hash:raise RuntimeError('Source/DLL identity changed')
        report.update(status='PASS',dll_unchanged=True,source_checkpoint_unchanged=True)
    except BaseException:
        import traceback
        report.update(status='FAILED',error=traceback.format_exc())
        raise
    finally:
        atomic_json(out/'report.json',report)


if __name__=='__main__':main()
