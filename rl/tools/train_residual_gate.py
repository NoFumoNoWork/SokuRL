"""Bounded scalar-gate pilots, exact source Adam and recorded reference continuation."""
from pathlib import Path
import argparse,os,json,time,hashlib,shutil,copy
import numpy as np,torch
from omegaconf import OmegaConf
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.logger import configure
from event_bc import private_game,package
from finetune_event_choice import native_view,evaluate
from train_response_window import zero_state
from train_action63 import AuditCallback
from train_hit_guard import Data,DATASET,FEATURES
from soku_rl.rl.recurrent_action63 import Action63RecurrentPPO
from soku_rl.rl.residual_gate import install_gate,gain,SCHEMA
from soku_rl.rl.ppo_reference import BoundedReference,ReferenceConfig,validate_joint
from soku_rl.rl.combat_branch_bc import ActualRecurrentHistory
from soku_rl.rl.frame_decisions import NativeDurationCallback
from soku_rl.rl.policy_context_log import PolicyContextLog
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.source_training import tree_equal
from game_runtime.identity import fingerprints
R=Path(__file__).resolve().parents[2]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def make_reference(model,data,identity):
 ref=BoundedReference(model,data,ReferenceConfig(**identity['config']),neighbors_enabled=identity['neighbors_enabled'])
 if 'fixed_schedule' in identity:
  f=identity['fixed_schedule'];ref.freeze_strength(f['factor'],f['origin_frames'])
 if 'window_supervision' in identity:ref.expand_window_supervision()
 assert ref.identity==identity
 return ref

def run(a):
 out=a.output.resolve();assert out.is_relative_to(R/'rl/runs') and not out.exists();out.mkdir()
 for k in ['TEMP','TMP','MPLCONFIGDIR','TORCH_HOME','CUDA_CACHE_PATH']:
  p=out/k;p.mkdir();os.environ[k]=str(p)
 torch.set_num_threads(1);source=a.source.resolve();rep=json.loads((source/'report.json').read_text());checkpoint=source/'final.zip';digest=sha(checkpoint)
 assert rep['status']=='PASS_BOUNDED_REFERENCE_PPO' and rep['checkpoint_restore'] and rep['private_dll_restored']
 identity=json.loads((source/'final-reference.json').read_text())['identity'];joint=validate_joint(source,identity)
 model=Action63RecurrentPPO.load(checkpoint,device='cpu');assert parameter_hash(model.policy)==joint['parameter_hash']
 data=Data();data.reference_identity=dict(dataset_sha256=sha(DATASET),features_sha256=sha(FEATURES/'report.json'))
 reference=make_reference(model,data,identity);reference.restore(source)
 if 'fixed_schedule' not in reference.identity:reference.freeze_strength(reference.config.factor(reference.frames_seen),reference.frames_seen)
 fixed_identity=copy.deepcopy(reference.identity);assert fixed_identity['fixed_schedule']['factor']==.91094970703125
 original=Action63RecurrentPPO.load(checkpoint,device='cpu');model.policy.set_training_mode(False)
 probe=torch.tensor(np.load(source/'after-context/game-000.npz')['obs'][:32]);state=tuple(torch.zeros(1,1,256) for _ in range(2));starts=torch.zeros(len(probe));starts[0]=1
 with torch.no_grad():old=model.policy.get_distribution(probe,state,starts)[0].distribution.probs.clone()
 migration=install_gate(model,.25,reference)
 with torch.no_grad():new=model.policy.get_distribution(probe,state,starts)[0].distribution.probs
 assert torch.equal(old,new),'Initial policy probabilities must be identical'
 frozen={k:v.clone() for k,v in model.policy.state_branch.state_dict().items() if not k.startswith('connection_gain.')}
 report=dict(status='PREPARING',schema=SCHEMA,pid=os.getpid(),started=time.time(),source=str(source),source_sha256=digest,source_parameter_hash=parameter_hash(original.policy),migration=migration,initial_distribution_exact=True,target_games=a.games,reference_identity=fixed_identity,training_games=[],cycles=[],source_identity=fingerprints(),mask='stockPPO, no new response filter',seed=a.seed)
 files=['rl/tools/train_residual_gate.py','rl/src/soku_rl/rl/residual_gate.py','rl/src/soku_rl/rl/state_residual.py','rl/src/soku_rl/rl/recurrent_action63.py','rl/src/soku_rl/rl/ppo_reference.py','rl/tools/finetune_event_choice.py']
 pins={f:sha(R/f) for f in files}
 for f in files:
  p=out/'code'/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(R/f,p)
 atomic_json(out/'identity.json',pins);atomic_json(out/'report.json',report)
 cfg=OmegaConf.to_container(OmegaConf.load(source/'environment.yaml'),resolve=True);cfg['runtime'].update(game_directory=str(out/'game'),command=[str(R/'.venv/python.exe'),'-B',str(R/'rl/tools/rollout_worker.py')],fresh_reset=True);cfg['output']=str(out)
 private_game(R/'rl/runs/post-reboot-startup-20261101/game',out/'game');OmegaConf.save(OmegaConf.create(cfg),out/'environment.yaml');dll=out/'game/modules/SokuRLBridge/SokuRLBridge.dll';dll_sha=sha(dll)
 os.environ.update(SOKURL_GAME_DIR=str(out/'game'),SOKURL_ANIMATION_PLAYERS_ONLY='1',SOKURL_COMPACT_OBSERVATION='0',SOKURL_COMBAT_PROVENANCE_V10='1');os.environ.pop('SOKURL_FAST_RESET_PROVIDER',None);os.environ.pop('SOKURL_ISOLATED_GAME_ROOT',None)
 scripts=package(R/'rl/runs/event-bc-features-final-20261026/effective.yaml');seeds=rep['evaluation_seeds']
 try:
  report['status']='EVALUATING_BEFORE';atomic_json(out/'report.json',report);report['before']=evaluate(model,cfg,out,'before',seeds,scripts,capture_context=True)
  assert sha(dll)==dll_sha
  # Freeze source/input identity and reference state jointly before native training.
  model.save(out/'initial.zip');reference.save(out,'initial');current=out;stem='initial';remaining=a.games;phase=0;cycles=0
  while remaining:
   lanes=2 if remaining==a.games else 1;limit=a.games-1 if lanes==2 else remaining;p=out/f'phase-{phase}';p.mkdir()
   with native_view(cfg,p,'student',a.seed+phase,lanes,scripts) as(raw,view,backend):
    model=Action63RecurrentPPO.load(current/(stem+'.zip'),env=view,device='cpu',force_reset=True,seed=a.seed+phase)
    check=Action63RecurrentPPO.load(current/(stem+'.zip'),device='cpu');assert tree_equal(model.policy.optimizer.state_dict(),check.policy.optimizer.state_dict())
    reference=make_reference(model,data,fixed_identity);reference.restore(current,stem)
    zero_state(model,lanes);np.random.seed(a.seed+phase);torch.manual_seed(a.seed+phase);model.set_logger(configure(str(p/'scalars'),['csv']));history=ActualRecurrentHistory();audit=AuditCallback(p,limit=limit)
    callback=CallbackList([NativeDurationCallback(),history,PolicyContextLog(p/'policy-context',training_tensors=True),audit]);origin=reference.frames_seen
    report.update(status='TRAINING',runtime_identity=backend.identity);atomic_json(out/'report.json',report)
    while len(audit.episodes)<limit:
     if cycles>=512:raise RuntimeError('Finite512rollout safety cap exceeded')
     t=time.perf_counter();reference.prepare_cycle(origin+int(view.native_frames.sum()));model.learn(model.n_steps*lanes,callback=callback,reset_num_timesteps=False);full=model.rollout_buffer.full
     if full:
      update=reference.update(origin+int(view.native_frames.sum()));history.refresh(model)
     else:
      reference.advance(origin+int(view.native_frames.sum()));update=reference.cancel_pending('PARTIAL_QUOTA_TAIL_NO_REFERENCE_UPDATE')
     model.logger.dump(model.num_timesteps)
     assert all(torch.equal(v,model.policy.state_branch.state_dict()[k]) for k,v in frozen.items()),'Source residual changed'
     assert .75<gain(model)<1.25
     report['cycles'].append(dict(cycle=cycles,full_rollout=full,seconds=time.perf_counter()-t,alpha=gain(model),epsilon=float(model.policy.state_branch.connection_gain.epsilon.detach()),transitions=model.num_timesteps,updates=model._n_updates,reference=update,native_frames=view.native_frames.tolist()))
     report['training_games']=report['training_games'][:a.games-remaining]+[dict(g,phase=phase) for g in audit.episodes];assert len(report['training_games'])<=a.games
     model.save(p/'latest.zip');reference.save(p,'latest');atomic_json(out/'report.json',report);cycles+=1
    n=len(audit.episodes);assert n<=remaining;remaining-=n;model.save(p/'final.zip');reference.save(p,'final');current=p;stem='final'
   assert sha(dll)==dll_sha;phase+=1
  assert len(report['training_games'])==a.games
  model.save(out/'final.zip');reference.save(out,'final');restored=Action63RecurrentPPO.load(out/'final.zip',device='cpu');ref=make_reference(restored,data,fixed_identity);ref.restore(out)
  assert tree_equal(model.policy.optimizer.state_dict(),restored.policy.optimizer.state_dict()) and gain(model)==gain(restored)
  report.update(status='EVALUATING_AFTER',final_alpha=gain(model));atomic_json(out/'report.json',report);report['after']=evaluate(restored,cfg,out,'after',seeds,scripts,capture_context=True)
  assert sha(checkpoint)==digest and sha(dll)==dll_sha and all(sha(R/f)==h for f,h in pins.items())
  report.update(status='PASS_GATE_PPO',finished=time.time(),final_sha256=sha(out/'final.zip'),source_residual_unchanged=True,checkpoint_optimizer_reference_restore=True,private_DLL_restored=True)
 except BaseException as e:
  import traceback
  report.update(status='FAIL',error=repr(e),traceback=traceback.format_exc());raise
 finally:atomic_json(out/'report.json',report)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--games',type=int,choices=[10,50],required=True);p.add_argument('--seed',type=int,default=2026110103);run(p.parse_args())
