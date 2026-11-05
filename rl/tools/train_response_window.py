"""Two-start bounded response-window PPO experiment; no native implementation changes."""
import argparse,os,json,time,shutil,hashlib
from pathlib import Path
import numpy as np
import torch
from omegaconf import OmegaConf
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.logger import configure
from event_bc import private_game,package
from finetune_event_choice import native_view,evaluate,evaluation_contract
from train_action63 import AuditCallback
from soku_rl.rl.response_window_ppo import ResponsePPO,ResponseCallback,SCHEMA,NARROW_SCHEMA
from soku_rl.rl.recurrent_action63 import Action63RecurrentPPO
from soku_rl.rl.combat_branch_bc import ActualRecurrentHistory
from soku_rl.rl.source_training import tree_equal
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.source_stream import atomic_json
from game_runtime.identity import fingerprints

ROOT=Path(__file__).resolve().parents[2]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def zero_state(model,lanes):
 z=lambda:tuple(torch.zeros(1,lanes,256) for _ in range(2))
 model._last_lstm_states=RNNStates(z(),z());model._last_obs=None;model._last_episode_starts=np.ones(lanes,bool);model.rollout_buffer.reset()
def run(args):
 if args.unfiltered and args.narrow_stun_mask:raise ValueError('Choose stock or narrow filtered objective')
 algorithm=Action63RecurrentPPO if args.unfiltered else ResponsePPO
 out=args.output.resolve();assert out.is_relative_to(ROOT/'rl/runs') and not out.exists();out.mkdir()
 for k in ('TEMP','TMP','MPLCONFIGDIR','TORCH_HOME','CUDA_CACHE_PATH'):
  p=out/k;p.mkdir();os.environ[k]=str(p)
 torch.set_num_threads(1)
 source=args.checkpoint.resolve();assert source.is_relative_to(ROOT/'rl/runs');source_sha=sha(source)
 settings=('learning_rate','n_steps','batch_size','n_epochs','gamma','gae_lambda','ent_coef')
 baseline=Action63RecurrentPPO.load(source,device='cpu');initial_hash=parameter_hash(baseline.policy)
 report=dict(status='PREPARING',schema=SCHEMA,pid=os.getpid(),started=time.time(),checkpoint=str(source),checkpoint_sha256=source_sha,initial_parameter_hash=initial_hash,training_games_target=10,student_games=[],cycles=[],reference_loss=False,source_identity=fingerprints(),network_reward_action_contract_unchanged=True,source_settings={k:getattr(baseline,k) for k in settings},source_updates=baseline._n_updates,source_transitions=baseline.num_timesteps,actor_filter='Conservative latest3 real-decision response candidates; pending tails retained explicitly, not asserted causal. Critic/GAE/history remain full.')
 report['unfiltered_control']=args.unfiltered
 report['narrow_stun_mask']=args.narrow_stun_mask
 if args.narrow_stun_mask:
  report['schema']=NARROW_SCHEMA
  report['actor_filter']='Only damage/guard-state attack decisions with no input-scoped native action or incoming native CH in3genuine-choice intervals; pending tails retained, no recovery-boundary exemption; full Critic/history.'
 files=['rl/tools/train_response_window.py','rl/src/soku_rl/rl/response_window_ppo.py','rl/src/soku_rl/rl/recurrent_action63.py','rl/tools/finetune_event_choice.py','platform/native/SokuRLBridge/SokuRLBridge.cpp']
 identity={f:sha(ROOT/f) for f in files}
 for f in files:
  p=out/'code'/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/f,p)
 atomic_json(out/'identity.json',identity);atomic_json(out/'report.json',report)
 cfg=OmegaConf.to_container(OmegaConf.load(ROOT/'rl/runs/c-fixed-reference100-20261101/to100/environment.yaml'),resolve=True)
 other=OmegaConf.to_container(OmegaConf.load(ROOT/'rl/runs/ppo50-executor-20261031/environment.yaml'),resolve=True)
 assert evaluation_contract(cfg)==evaluation_contract(other),'Two source environments differ'
 cfg['runtime']['game_directory']=str(out/'game');cfg['runtime']['command']=[str(ROOT/'.venv/python.exe'),'-B',str(ROOT/'rl/tools/rollout_worker.py')];cfg['runtime']['fresh_reset']=True;cfg['output']=str(out)
 private_game(ROOT/'rl/runs/post-reboot-startup-20261101/game',out/'game');OmegaConf.save(OmegaConf.create(cfg),out/'environment.yaml')
 dll=out/'game/modules/SokuRLBridge/SokuRLBridge.dll';dll_sha=sha(dll)
 os.environ.update(SOKURL_GAME_DIR=str(out/'game'),SOKURL_ANIMATION_PLAYERS_ONLY='1',SOKURL_COMPACT_OBSERVATION='0',SOKURL_COMBAT_PROVENANCE_V10='1');os.environ.pop('SOKURL_FAST_RESET_PROVIDER',None);os.environ.pop('SOKURL_ISOLATED_GAME_ROOT',None)
 scripts=package(ROOT/'rl/runs/event-bc-features-final-20261026/effective.yaml');seeds=[2026102801,2026103810]
 try:
  report['status']='EVALUATING_BEFORE';atomic_json(out/'report.json',report)
  report['before']=evaluate(baseline,cfg,out,'before',seeds,scripts,capture_context=True)
  # Frozen native gate checks callback/input metadata before any optimizer update.
  gate=out/'native-gate';gate.mkdir()
  with native_view(cfg,gate,'gate',args.seed,2,scripts) as(raw,view,backend):
   raw.auto_reset=False;credit=ResponseCallback(view,narrow_stun=args.narrow_stun_mask);obs=view.reset();z=lambda:tuple(torch.zeros(1,2,256) for _ in range(2));memory=RNNStates(z(),z());starts=np.ones(2,bool)
   for step in range(64):
    with torch.no_grad():action,_,_,memory=baseline.policy(torch.tensor(obs),memory,torch.tensor(starts,dtype=torch.float32),deterministic=False)
    obs,_,done,infos=view.step(action.numpy());starts=done
    if done.any():raise RuntimeError('Unexpected complete game in frozen256F gate; preserve evidence')
   classified=[credit.window.classify(i,True)[1] for i in credit.window.items]
   assert credit.window.responses['NATIVE_INPUT_RESPONSE']>0
   if not args.narrow_stun_mask:assert 'ATTACK_WITHOUT_OBSERVED_RESPONSE_WINDOW' in classified
   report['native_gate']=dict(decisions=128,completed_games=0,PPO_updates=0,responses=dict(credit.window.responses),classifications={k:classified.count(k) for k in set(classified)},model_unchanged=parameter_hash(baseline.policy)==initial_hash)
  assert sha(dll)==dll_sha
  checkpoint=source;remaining=10;phase=0;global_cycles=0
  while remaining:
   lanes=2 if remaining==10 else 1;limit=9 if lanes==2 else remaining;p=out/f'phase-{phase}';p.mkdir();report.update(status='TRAINING',phase=phase,lanes=lanes);atomic_json(out/'report.json',report)
   with native_view(cfg,p,'student',args.seed+phase,lanes,scripts) as(raw,view,backend):
    model=algorithm.load(checkpoint,env=view,device='cpu',force_reset=True,seed=args.seed+phase);comparison=Action63RecurrentPPO.load(checkpoint,device='cpu')
    assert parameter_hash(model.policy)==parameter_hash(comparison.policy) and tree_equal(model.policy.optimizer.state_dict(),comparison.policy.optimizer.state_dict())
    np.random.seed(args.seed+phase);torch.manual_seed(args.seed+phase);zero_state(model,lanes);model.set_logger(configure(str(p/'scalars'),['csv']));credit=ResponseCallback(view,audit_folder=p/'rollout-audit',narrow_stun=args.narrow_stun_mask);history=ActualRecurrentHistory();audit=AuditCallback(p,limit=limit);callback=CallbackList([credit,history,audit]);phase_cycles=[]
    while len(audit.episodes)<limit:
     if global_cycles>=64:raise RuntimeError('Finite64rollout safety cap reached')
     t=time.perf_counter();model.learn(model.n_steps*lanes,callback=callback,reset_num_timesteps=False);full=model.rollout_buffer.full
     model.logger.dump(model.num_timesteps)
     if full:history.refresh(model)
     row=dict(cycle=global_cycles,phase=phase,seconds=time.perf_counter()-t,full_rollout=full,native_frames=view.native_frames.tolist(),ppo_updates=model._n_updates,transitions=model.num_timesteps,parameter_hash=parameter_hash(model.policy),credit=credit.summaries[-1] if full else dict(partial_rollout_not_updated=True))
     phase_cycles.append(row);report['cycles'].append(row);global_cycles+=1;report['student_games']=report['student_games'][:10-remaining]+[dict(g,phase=phase) for g in audit.episodes]
     if len(report['student_games'])>10:raise RuntimeError('Training quota exceeded')
     report.update(completed_games=len(report['student_games']),runtime_identity=backend.identity);atomic_json(out/'report.json',report);atomic_json(p/'credit.json',credit.summaries);model.save(p/'latest.zip')
    completed=len(audit.episodes);assert completed<=remaining
    model.save(p/'final.zip');checkpoint=p/'final.zip';remaining-=completed
   assert sha(dll)==dll_sha
   phase+=1
  assert len(report['student_games'])==10;shutil.copyfile(checkpoint,out/'final.zip');restored=algorithm.load(out/'final.zip',device='cpu');assert parameter_hash(model.policy)==parameter_hash(restored.policy) and tree_equal(model.policy.optimizer.state_dict(),restored.policy.optimizer.state_dict())
  report['status']='EVALUATING_AFTER';atomic_json(out/'report.json',report);report['after']=evaluate(restored,cfg,out,'after',seeds,scripts,capture_context=True)
  assert sha(source)==source_sha and sha(dll)==dll_sha and all(sha(ROOT/f)==h for f,h in identity.items())
  report.update(status='PASS_RESPONSE_WINDOW_PPO10',final_sha256=sha(out/'final.zip'),checkpoint_restore=True,private_DLL_restored=True,source_checkpoint_unchanged=True,finished=time.time())
 except BaseException as error:
  import traceback
  report.update(status='FAIL',error=repr(error),traceback=traceback.format_exc());raise
 finally:atomic_json(out/'report.json',report)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=2026110103);p.add_argument('--unfiltered',action='store_true');p.add_argument('--narrow-stun-mask',action='store_true');run(p.parse_args())
