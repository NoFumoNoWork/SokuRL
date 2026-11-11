"""Frozen paired evaluation for factual or ID-preserving grounded checkpoints."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import psutil
import torch
from omegaconf import OmegaConf

import finetune_event_choice as evaluation
from event_bc import private_game, package, identity
from soku_rl.env import hisouten_env
from soku_rl.env.match import PlayerSetup
from soku_rl.rl.cross_teaching import OriginalGodPolicy
from soku_rl.rl.passive_opponents import PassiveOpponent
from soku_rl.rl.factual_history_ppo import FactualHistoryPPO, FactualHistoryView
from soku_rl.rl.grounded_ppo import GroundedPPO
from soku_rl.rl.fast_rollout import fast_runtime
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.settlement_labels import sha256, check_file
from soku_rl.rl.source_stream import atomic_json
from train_style_ppo import parent_reward
from analyze_pressure_retention import summary

ROOT = Path(__file__).resolve().parents[2]
PARENT = Path('P:/SokuRL/runs/curriculum3100-3500-20261109/cirno100-second')
BRIDGE = Path('P:/SokuRL/runs/fresh-reset-new-roles-20261108/build/Release/SokuRLBridge.dll')
BRIDGE_SHA = '47ede4332ddd484ffab880044291ef69a0a10293ee1c8dc380d174ffc6193157'
SEEDS = (2026123401,2026123417,2026123433,2026123459,2026123477,2026123493,2026123511,2026123529,2026123547,2026123563)
SCRIPTS = {0:'00_reimu_main.ai',1:'01_marisa_main.ai',5:'05_youmu_main.ai',16:'16_chirno_main.ai'}


def run(args):
    out = args.output.resolve()
    if out.exists() or not out.is_relative_to(Path('P:/SokuRL/runs').resolve()):
        raise ValueError('Fresh P output required')
    if args.passive and args.character != 1:
        raise ValueError('Existing passive policy supports Marisa only')
    if not (0 <= args.seed_start < 10 and 1 <= args.seed_count <= 10-args.seed_start):
        raise ValueError('Invalid fixed seed range')
    check_file(args.checkpoint, args.checkpoint_sha)
    check_file(BRIDGE, BRIDGE_SHA)
    out.mkdir(parents=True)
    for key in ('TEMP','TMP','TORCH_HOME','MPLCONFIGDIR','CUDA_CACHE_PATH'):
        folder=out/key;folder.mkdir();os.environ[key]=str(folder)
    torch.set_num_threads(1)
    cfg=OmegaConf.to_container(OmegaConf.load(PARENT/'environment.yaml'),resolve=True)
    cfg['runtime'].update(game_directory=str(out/'game'),fixed_weather=None,fresh_reset=True,record_replays=False)
    cfg['output']=str(out)
    reward,binding=parent_reward(PARENT);hisouten_env.CombatReward=reward
    os.environ.update(SOKURL_GAME_DIR=str(out/'game'),SOKURL_ANIMATION_PLAYERS_ONLY='1',SOKURL_COMPACT_OBSERVATION='0',SOKURL_COMBAT_PROVENANCE_V10='1',SOKURL_WEATHER_HP_AUDIT='1',SOKURL_WEATHER_LOG_ROOT=str(out/'weather-records'))
    for key in ('SOKURL_FAST_RESET_PROVIDER','SOKURL_ISOLATED_GAME_ROOT'):os.environ.pop(key,None)
    seeds=SEEDS[args.seed_start:args.seed_start+args.seed_count]
    report=dict(status='PREPARING',pid=os.getpid(),created=psutil.Process().create_time(),started=time.time(),
                checkpoint=str(args.checkpoint),checkpoint_sha256=args.checkpoint_sha,loader=args.loader,
                character=args.character,passive=args.passive,seeds=list(seeds),training_updates=0,reward_binding=binding)
    atomic_json(out/'report.json',report)
    original=evaluation.native_view
    try:
        pins=identity()
        # Other active implementation files can change; pin this frozen path,
        # existing platform files and inference code, not unrelated trainer work.
        atomic_json(out/'identity.json',dict(pins,driver_sha256=sha256(__file__)))
        cls=GroundedPPO if args.loader=='grounded' else FactualHistoryPPO
        model=cls.load(args.checkpoint,device='cpu')
        before=parameter_hash(model.policy);counts=(model.num_timesteps,model._n_updates)
        OmegaConf.save(OmegaConf.create(cfg),out/'environment.yaml')
        private_game(ROOT/'rl/runs/post-reboot-startup-20261101/game',out/'game',bridge=BRIDGE)
        scripts=package(PARENT/'environment.yaml')
        opponent=PassiveOpponent('evasive_keepaway') if args.passive else OriginalGodPolicy(scripts,SCRIPTS[args.character])
        @contextmanager
        def matchup(*a,**kw):
            with original(*a,**kw) as (raw,base,backend):
                raw.opponents=[opponent];raw.setups=[PlayerSetup(args.character,0,0)];raw.probabilities=np.ones(1)
                base.audit_feedback=False
                for c in base.controllers:c.audit_feedback=False
                if not backend.identity['fresh_reset'] or backend.identity['fixed_weather'] is not None:
                    raise RuntimeError('Natural weather/fresh reset contract changed')
                report.update(status='EVALUATING',runtime_identity=backend.identity)
                atomic_json(out/'report.json',report)
                yield raw,FactualHistoryView(base),backend
        evaluation.native_view=matchup
        with fast_runtime():
            rows=evaluation.evaluate(model,cfg,out,'evaluation',seeds,scripts,capture_context=args.capture_context)
        if len(rows)!=2*len(seeds) or before!=parameter_hash(model.policy) or counts!=(model.num_timesteps,model._n_updates):
            raise RuntimeError('Frozen evaluation identity/count failure')
        check_file(args.checkpoint,args.checkpoint_sha)
        check_file(out/'game/modules/SokuRLBridge/SokuRLBridge.dll',BRIDGE_SHA)
        report.update(status='PASS_FROZEN_ROSTER',completed_games=len(rows),summary=summary(rows),
                      dll_restored=True,parameter_hash=before,counters=list(counts),finished=time.time())
    except BaseException:
        report.update(status='FAILED',error=traceback.format_exc(),finished=time.time());raise
    finally:
        evaluation.native_view=original
        atomic_json(out/'report.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--checkpoint-sha',required=True)
    p.add_argument('--loader',choices=('factual','grounded'),default='factual')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--character',type=int,choices=tuple(SCRIPTS),required=True)
    p.add_argument('--passive',action='store_true')
    p.add_argument('--seed-start',type=int,default=0)
    p.add_argument('--seed-count',type=int,default=5)
    p.add_argument('--capture-context',action='store_true')
    run(p.parse_args())
