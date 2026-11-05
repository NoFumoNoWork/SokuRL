"""Two bounded student PPO rollouts with recorded-key retention, no long train."""
import argparse,os,time
from pathlib import Path
import numpy as np
import torch
from omegaconf import OmegaConf
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.logger import configure
from event_bc import private_game,package
from train_hit_guard import Data,ENVIRONMENT,TEMPLATE
from finetune_event_choice import initialize_ppo,native_view
from train_action63 import AuditCallback
from soku_rl.rl.frame_decisions import NativeDurationCallback
from soku_rl.rl.combat_branch_bc import BranchBC,ActualRecurrentHistory,GROUPS
from soku_rl.rl.recurrent_action63 import Action63RecurrentPPO,SequenceActorBC,causal_actor_distribution
from soku_rl.rl.reference_retention import KeyReference,retain_nodes,schedule
from soku_rl.rl.event_choice import ChoiceMetrics
from soku_rl.rl.policy_context_log import PolicyContextLog
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.settlement_labels import read_json,sha256,check_file
from soku_rl.rl.source_stream import atomic_json

ROOT=Path(__file__).resolve().parents[2]
BC=ROOT/'rl/runs/protected-checkpoints/cp_bc_hitguard_20261029_a5396922/model.zip'
DIGEST='a5396922bac9b19e9ecd6111ae8d016b0573e035875c03029df74c22d4b0abd0'


def score(model,data,games):
    metric=ChoiceMetrics();model.policy.set_training_mode(False)
    for game in games:
        for ep in data.episodes(game):
            state=tuple(torch.zeros(1,1,256) for _ in range(2));lp=[]
            for at in range(0,len(ep['obs']),512):
                x=torch.as_tensor(ep['obs'][at:at+512]);starts=torch.zeros(len(x));starts[0]=int(at==0)
                with torch.no_grad():d,state=causal_actor_distribution(model.policy,x,state,starts)
                lp.append(d.distribution.logits.numpy())
            metric.add(dict(ep,objective_groups=ep['branch_groups']),np.concatenate(lp))
    return metric.result()


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--bank',type=Path,required=True);p.add_argument('--cycles',type=int,default=2)
    p.add_argument('--transition-native-frames',type=int,default=131072);args=p.parse_args()
    out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs') or not 1<=args.cycles<=2:raise ValueError('Fresh bounded smoke output required')
    import psutil
    if any((p.info['name'] or '').lower()=='th123.exe' for p in psutil.process_iter(['name'])):raise RuntimeError('Game resource busy')
    out.mkdir(parents=True)
    for k in ('TEMP','TMP','MPLCONFIGDIR','TORCH_HOME','CUDA_CACHE_PATH'):
        folder=out/k;folder.mkdir();os.environ[k]=str(folder)
    started=time.perf_counter();torch.set_num_threads(1);check_file(BC,DIGEST)
    data=Data();reference=KeyReference(args.bank)
    if reference.report['checkpoint_sha256']!=DIGEST:raise ValueError('Wrong frozen reference encoder')
    chosen=next(g for g,i in reference.game_ids.items() if set(reference.bank['group'][reference.bank['game']==i])==set(GROUPS))
    cfg=OmegaConf.to_container(OmegaConf.load(ENVIRONMENT),resolve=True);cfg['num_envs']=2
    cfg['runtime']['game_directory']=str(out/'game');cfg['runtime']['fresh_reset']=True;cfg['output']=str(out)
    cfg['runtime']['command']=[str(ROOT/'.venv/python.exe'),'-B',str(ROOT/'rl/tools/rollout_worker.py')]
    private_game(TEMPLATE,out/'game');dll=out/'game/modules/SokuRLBridge/SokuRLBridge.dll';baseline=sha256(dll)
    os.environ.update(SOKURL_GAME_DIR=str(out/'game'),SOKURL_ANIMATION_PLAYERS_ONLY='1',SOKURL_COMPACT_OBSERVATION='0',SOKURL_COMBAT_PROVENANCE_V10='1')
    for k in ('SOKURL_FAST_RESET_PROVIDER','SOKURL_ISOLATED_GAME_ROOT'):os.environ.pop(k,None)
    scripts=package(ENVIRONMENT);source_model=Action63RecurrentPPO.load(BC,device='cpu')
    settings=OmegaConf.to_container(OmegaConf.load(ROOT/'rl/config/action63_lstm256.yaml'),resolve=True)['ppo']
    report=dict(status='RUNNING',smoke_only=True,source_sha256=DIGEST,cycles=[],settings=settings,
        source_anchor_coefficient=.1,neighbor_reference_coefficient=.05,transition_native_frames=args.transition_native_frames,
        schedule='linear in total native frames, not wins; test value not a long-training budget',
        reference_scope='Known train nodes only; cross-game retrieval, source CE plus independent soft neighbor loss. No labels for ordinary live frames.',
        executor='reaction_transition_v2',rewards_changed=False,sealed_test_used=False)
    try:
        with native_view(cfg,out,'retention',2026103101,2,scripts) as (_,view,backend):
            model=initialize_ppo(source_model,view,settings,2026103101)
            if parameter_hash(model.policy)!=parameter_hash(source_model.policy):raise RuntimeError('Initialization mismatch')
            model.set_logger(configure(str(out/'scalars'),['csv']))
            history=ActualRecurrentHistory();audit=AuditCallback(out,limit=None)
            callbacks=CallbackList([NativeDurationCallback(),history,PolicyContextLog(out/'policy-context'),audit])
            hard=BranchBC(model);soft=SequenceActorBC(model,coefficient=.05,learning_rate=.001)
            validation=data.validation[:4];report['validation_games']=validation
            report['before']=score(model,data,validation);model.save(out/'initial.zip')
            for cycle in range(args.cycles):
                old=model._n_updates;model.learn(model.n_steps*2,callback=callbacks,reset_num_timesteps=False)
                if model._n_updates<=old:raise RuntimeError('No PPO update')
                ppo_hash=parameter_hash(model.policy);after_ppo=score(model,data,validation)
                factor=schedule(int(view.native_frames.sum()),args.transition_native_frames)
                updates=retain_nodes(model,data,reference,hard,soft,chosen,factor,
                    chunks_per_group=1,require_all=True)
                after_ref=score(model,data,validation);history.refresh(model)
                model.save(out/f'cycle-{cycle+1:02d}.zip')
                report['cycles'].append(dict(cycle=cycle+1,native_frames=view.native_frames.tolist(),
                    ppo_epochs=model._n_updates,after_ppo=after_ppo,after_reference=after_ref,
                    ppo_hash=ppo_hash,reference_hash=parameter_hash(model.policy),factor=factor,updates=updates))
                atomic_json(out/'report.json',report)
            report['episodes']=audit.episodes;report['native_frames']=view.native_frames.tolist()
            model.save(out/'final.zip');restored=Action63RecurrentPPO.load(out/'final.zip',device='cpu')
            if parameter_hash(restored.policy)!=parameter_hash(model.policy):raise RuntimeError('Save/restore mismatch')
            torch.save(dict(hard=hard.bc.optimizer.state_dict(),soft=soft.optimizer.state_dict(),
                hard_updates=hard.bc.updates,soft_updates=soft.updates),out/'retention-state.pt')
            report['runtime_identity']=backend.identity
        if sha256(dll)!=baseline:raise RuntimeError('Private DLL restoration failed')
        if sha256(args.bank/'train.npz')!=reference.sha256:raise RuntimeError('Reference bank changed')
        check_file(BC,DIGEST);report.update(status='PASS_BOUNDED_KEY_RETENTION_SMOKE',private_dll_restored=True,
            checkpoint_restore=True,seconds=time.perf_counter()-started,bank_sha256=reference.sha256)
    except BaseException as error:
        report.update(status='FAIL',error=repr(error));raise
    finally:atomic_json(out/'report.json',report)
    print(dict(status=report['status'],native_frames=report['native_frames'],complete_games=len(report['episodes']),seconds=report['seconds']))


if __name__=='__main__':main()
