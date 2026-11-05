"""Complete the existing1506 group's25/50/75 frozen same-five trajectory."""
from pathlib import Path
import argparse,os,time,traceback,shutil,json,hashlib
import numpy as np
import torch
from omegaconf import OmegaConf
from event_bc import private_game,package,identity
from train_position_residual_ppo import five_games,TEMPLATE,BC,PROTECTED,HASH,sha,read
from soku_rl.rl.position_reference_ppo import PositionCombinedPPO
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.ppo import parameter_hash
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'rl/runs/position-combined-20261103/formal'

def run(out):
    import psutil
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs'):raise ValueError('Fresh project-local output required')
    if any((p.info['name'] or '').lower()=='th123.exe' for p in psutil.process_iter(['name'])):raise RuntimeError('Existing game ownership unresolved')
    out.mkdir()
    for key in ('TEMP','TMP','MPLCONFIGDIR','TORCH_HOME','CUDA_CACHE_PATH'):
        p=out/key;p.mkdir();os.environ[key]=str(p)
    torch.set_num_threads(1)
    original=read(SOURCE/'report.json')
    if original['status']!='PASS_POSITION_COMBINED100' or len(original['training_games'])!=100:raise ValueError('History group not completed')
    cfg=OmegaConf.to_container(OmegaConf.load(SOURCE/'environment.yaml'),resolve=True)
    cfg['runtime'].update(game_directory=str(out/'game'),command=[str(ROOT/'.venv/python.exe'),'-B',str(ROOT/'rl/tools/rollout_worker.py')],fresh_reset=True)
    cfg['output']=str(out);OmegaConf.save(OmegaConf.create(cfg),out/'environment.yaml')
    private_game(TEMPLATE,out/'game');dll=out/'game/modules/SokuRLBridge/SokuRLBridge.dll';dll_hash=sha(dll)
    os.environ.update(SOKURL_GAME_DIR=str(out/'game'),SOKURL_ANIMATION_PLAYERS_ONLY='1',SOKURL_COMPACT_OBSERVATION='0',SOKURL_COMBAT_PROVENANCE_V10='1')
    for key in ('SOKURL_FAST_RESET_PROVIDER','SOKURL_ISOLATED_GAME_ROOT'):os.environ.pop(key,None)
    scripts=package(ROOT/'rl/runs/event-bc-features-final-20261026/effective.yaml')
    report=dict(status='EVALUATING',pid=os.getpid(),started=time.time(),source=str(SOURCE),trajectory={},training_updates=0,sealed_test_used=False)
    pins=identity()['files'];pins['rl/tools/evaluate_history_milestones.py']=sha(__file__)
    for f in ['rl/tools/train_position_residual_ppo.py','rl/src/soku_rl/rl/position_residual_ppo.py','rl/src/soku_rl/rl/position_reference_ppo.py','rl/src/soku_rl/rl/state_residual.py','rl/src/soku_rl/rl/position_actor_residual_bc.py']:
        pins[f]=sha(ROOT/f)
    atomic_json(out/'identity.json',pins)
    for n,stem in [(0,'before'),(100,'after')]:
        v=read(SOURCE/(stem+'.json'));shutil.copyfile(SOURCE/(stem+'.json'),out/f'eval-{n}.json')
        report['trajectory'][str(n)]=dict(actual_training_games=n,evaluation=v,reused_from=str(SOURCE/(stem+'.json')))
    try:
        for n in (25,50,75):
            node=next(v for v in original['milestones'] if v['milestone']==n);checkpoint=Path(node['checkpoint']);digest=sha(checkpoint)
            model=PositionCombinedPPO.load(checkpoint,device='cpu')
            if parameter_hash(model.policy)!=node['parameter_hash']:raise RuntimeError('Milestone parameter identity changed')
            report['current_milestone']=n;atomic_json(out/'report.json',report)
            evaluation=five_games(model,cfg,out,f'eval-{n}',scripts,report)
            if sha(checkpoint)!=digest or sha(dll)!=dll_hash:raise RuntimeError('Frozen evaluation changed checkpoint/deployment')
            report['trajectory'][str(n)]=dict(actual_training_games=node['actual_completed_games'],
                transitions=model.num_timesteps,ppo_updates=model._n_updates,checkpoint_sha256=digest,evaluation=evaluation)
            atomic_json(out/'report.json',report)
        for n,stem in [(0,'initial'),(100,'final')]:
            model=PositionCombinedPPO.load(SOURCE/(stem+'.zip'),device='cpu')
            report['trajectory'][str(n)].update(transitions=model.num_timesteps,ppo_updates=model._n_updates)
        if not all(sha(p)==HASH for p in PROTECTED) or not all(sha(ROOT/f)==h for f,h in pins.items()):raise RuntimeError('Frozen source/protected model changed')
        report.update(status='PASS_HISTORY_FIVE_POINT_TRAJECTORY',finished=time.time(),private_dll_restored=True)
    except BaseException as error:
        report.update(status='FAIL',error=repr(error),traceback=traceback.format_exc(),finished=time.time());raise
    finally:atomic_json(out/'report.json',report)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
