"""Isolated Actor-residual BC experiment; workflow frozen from history-BC control."""
from pathlib import Path
import argparse,json,time,os,copy,hashlib,random
import numpy as np,torch
from train_hit_guard import Data,FEATURES,DATASET
from soku_rl.rl.position_actor_residual_bc import attach_past_history as attach_history
from soku_rl.rl.position_actor_residual_bc import initialize,optimizer_for,step,save_actor,load_actor,SCHEMA
from soku_rl.rl.recurrent_action63 import causal_actor_distribution
from soku_rl.rl.danger_contract import FIGHTER_WIDTH
from soku_rl.rl.combat_branch_bc import GROUPS
from soku_rl.rl.event_choice import ChoiceMetrics
from soku_rl.rl.settlement_labels import check_file,sha256
from soku_rl.rl.source_stream import atomic_json
from game_runtime.identity import fingerprints
R=Path(__file__).resolve().parents[2];PREP=R/'rl/runs/position-history-bc-prep-20261102/data';SOURCE=R/'rl/runs/protected-checkpoints/cp_bc_hitguard_20261029_a5396922/model.zip'

def validation_patience(epoch,bad,improved,complete_warmup):
 # Warmup remains fully validated and eligible for best-model selection, but
 # its tiny changes cannot stop the run before the joint Actor gets trained.
 return 0 if improved or (complete_warmup and epoch==0) else bad+1

def validation_gate(epoch,bad,value,best,complete_warmup,no_early_stopping):
 delta=0. if no_early_stopping else .001
 improved=value<best-delta
 bad=validation_patience(epoch,bad,improved,complete_warmup)
 return improved,bad,(not no_early_stopping and bad>=2)

def run(a):
 out=a.output.resolve();assert out.is_relative_to(R/'rl/runs') and not out.exists();out.mkdir()
 for k in ['TEMP','TMP','MPLCONFIGDIR','TORCH_HOME','CUDA_CACHE_PATH']:
  q=out/k;q.mkdir();os.environ[k]=str(q)
 torch.set_num_threads(1);torch.manual_seed(20261102);np.random.seed(20261102);random.seed(20261102)
 if not torch.cuda.is_available():raise RuntimeError('CUDA required; no device fallback')
 device='cuda';torch.backends.cuda.matmul.allow_tf32=False
 assert sha256(SOURCE)=='a5396922bac9b19e9ecd6111ae8d016b0573e035875c03029df74c22d4b0abd0'
 data=Data();receipt=json.loads((PREP/'report.json').read_text());assert receipt['status']=='PASS_POSITION_HISTORY_PREPARATION';cases={v['game_id']:v for v in receipt['games']};assert set(cases)==set(data.train+data.validation)
 actor=initialize(SOURCE,device);optimizer=optimizer_for(actor,a.history_learning_rate);frozen={k:v.detach().cpu().clone() for k,v in actor.base.state_dict().items() if not k.startswith(('lstm_actor.','action_net.','mlp_extractor.policy_net.'))}
 files=['rl/tools/train_position_actor_residual_bc.py','rl/src/soku_rl/rl/position_actor_residual_bc.py','rl/src/soku_rl/rl/position_history_bc.py','rl/src/soku_rl/rl/position_history.py','rl/src/soku_rl/rl/position_history_encoder.py','rl/src/soku_rl/rl/recurrent_action63.py','rl/src/soku_rl/rl/state_residual.py']
 pins={f:sha256(R/f) for f in files}
 import shutil
 for f in files:
  q=out/'code'/f;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(R/f,q)
 atomic_json(out/'identity.json',dict(runtime=fingerprints(),files=pins))
 rng=np.random.default_rng(20261102);train=data.train[:1] if a.smoke else list(data.train);validation=data.validation[:1] if a.smoke else list(data.validation);trainprobe=sorted(rng.choice(data.train,min(16,len(data.train)),replace=False).tolist()) if not a.smoke else train
 orders=[rng.permutation(train).tolist() for _ in range(1 if a.smoke else 2)]
 report=dict(status='PREPARING',schema=SCHEMA,pid=os.getpid(),started=time.time(),source_sha256=sha256(SOURCE),data_sha256=sha256(DATASET),position_manifest_sha256=sha256(PREP/'report.json'),max_epochs=len(orders),train_games=len(train),validation_games=len(validation),sealed_test_used=False,value_coefficient=0,optimizer=f'freshSGD history{a.history_learning_rate}/Actor.0001',history_learning_rate=a.history_learning_rate,complete_warmup=a.complete_warmup,phase1='history only',phase2='history+ActorLSTM/head;sharedencoder/residual/Criticfrozen',patience=2,min_improvement=.001,history_offsets=[6,12,24,36,60],observation_width=1506,history_width=25,connection='after ActorMLP128 before action head; current excluded',metrics=[],games_completed=0,updates=0,order=orders,smoke=a.smoke)
 report.update(early_stopping_enabled=not a.no_early_stopping,patience=None if a.no_early_stopping else 2,min_improvement=0. if a.no_early_stopping else .001)
 atomic_json(out/'report.json',report)
 def episodes(game):
  c=cases[game];check_file(PREP/c['sidecar'],c['sha256']);positions=np.load(PREP/c['sidecar'])['positions']
  for ep in data.episodes(game):yield attach_history(ep,positions,FIGHTER_WIDTH)
 def score(games):
  actor.set_training_mode(False);branch=ChoiceMetrics();native=ChoiceMetrics()
  with torch.no_grad():
   for game in games:
    for ep in episodes(game):
     state=tuple(torch.zeros(1,1,256,device=device) for _ in range(2));parts=[]
     for at in range(0,len(ep['obs']),512):
      x=torch.as_tensor(ep['obs'][at:at+512],device=device);s=torch.zeros(len(x),device=device);s[0]=int(at==0);dist,state=causal_actor_distribution(actor,x,state,s);parts.append(dist.distribution.logits.cpu().numpy())
     lp=np.concatenate(parts);original=dict(ep,obs=ep['obs'][:,:1481]);branch.add(dict(original,objective_groups=ep['branch_groups']),lp);native.add(dict(original,objective_groups=ep['groups']),lp)
  return dict(branches=branch.result(),native_groups=native.result())
 def macro(v):return float(np.mean([v['branches']['groups'][g]['nll'] for g in GROUPS]))
 best=float('inf');bestpath=None;bad=0;stop=False;updates=0
 def checkpoint(path,epoch,index):
  progress=dict(epoch=epoch,next_game=index,joint=epoch>0,updates=updates,best_score=best,best_path=bestpath,bad_checks=bad,numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),orders=orders,report=copy.deepcopy(report),source_files=pins)
  save_actor(path,actor,SOURCE,optimizer,progress)
 try:
  report['status']='INITIAL_FIXED_VALIDATION';atomic_json(out/'report.json',report);val=score(validation);tr=score(trainprobe);best=macro(val);bestpath='initial.pt';report['metrics'].append(dict(epoch=-1,games=0,validation=val,train_probe=tr,macro_nll=best));report['best_checkpoint']=bestpath;checkpoint(out/'initial.pt',-1,0)
  # Migration must preserve full causal probabilities, tested on real train data.
  ep=next(episodes(train[0]));x=torch.as_tensor(ep['obs'][:128],device=device);s=torch.zeros(len(x),device=device);s[0]=1;zero=lambda:tuple(torch.zeros(1,1,256,device=device) for _ in range(2))
  actor.set_training_mode(False)
  with torch.no_grad():
   old=causal_actor_distribution(actor.base,x[:,:1481],zero(),s)[0].distribution.probs;new=causal_actor_distribution(actor,x,zero(),s)[0].distribution.probs
  assert torch.equal(old,new),'Full initial policy must match source exactly';report['initial_policy_identity']=True
  for epoch,order in enumerate(orders):
   actor.set_joint(epoch>0);counts={g:0 for g in GROUPS}
   for index,game in enumerate(order,1):
    t=time.perf_counter();losses=[]
    for ep in episodes(game):
     for at in range(0,len(ep['obs']),256):
      for group in GROUPS:
       row=step(actor,optimizer,ep,at,min(len(ep['obs']),at+256),group,device)
       if row:updates+=1;counts[group]+=row['n'];losses.append(row)
    for k,v in frozen.items():
     if not torch.equal(v,actor.base.state_dict()[k].detach().cpu()):raise RuntimeError('Frozen original block changed:'+k)
    report.update(status='TRAINING',epoch=epoch+1,games_in_epoch=index,games_completed=report['games_completed']+1,updates=updates,last_game_seconds=time.perf_counter()-t,branch_labels_seen=counts,last_train_nll=float(np.mean([v['nll'] for v in losses])) if losses else None)
    if a.smoke or index==20 or index%100==0 or index==len(order):
     report['status']='FIXED_VALIDATION';atomic_json(out/'report.json',report);val=score(validation);tr=score(trainprobe);value=macro(val);improved,bad,should_stop=validation_gate(epoch,bad,value,best,a.complete_warmup,a.no_early_stopping)
     item=dict(epoch=epoch+1,games=index,validation=val,train_probe=tr,macro_nll=value,train_validation_nll_gap=val['branches']['nll']-tr['branches']['nll'],improved=improved);report['metrics'].append(item)
     if improved:best=value;bestpath=f'epoch-{epoch+1}-game-{index:03d}.pt'
     report.update(best_checkpoint=bestpath,best_macro_nll=best,bad_validation_checks=bad)
     checkpoint(out/f'epoch-{epoch+1}-game-{index:03d}.pt',epoch,index)
     if not a.smoke and should_stop:stop=True
    if index%20==0 or stop or index==len(order):checkpoint(out/'latest.pt',epoch,index)
    atomic_json(out/'report.json',report)
    if stop:break
   if not stop and not a.smoke and sum(counts.values())!=180957:raise RuntimeError('Full epoch must retain every original train label exactly once')
   if stop:break
  checkpoint(out/'final.pt',epoch,index);restored,payload=load_actor(out/'final.pt',device);assert all(torch.equal(v,restored.state_dict()[k]) for k,v in actor.state_dict().items())
  opt=optimizer_for(restored);opt.load_state_dict(payload['optimizer'])
  from soku_rl.rl.source_training import tree_equal
  assert tree_equal(optimizer.state_dict(),opt.state_dict());assert all(sha256(R/f)==h for f,h in pins.items())
  report.update(status='PASS_POSITION_HISTORY_BC_SMOKE' if a.smoke else 'PASS_POSITION_HISTORY_BC',early_stopped=stop,finished=time.time(),checkpoint_restore=True,source_unchanged=sha256(SOURCE)==report['source_sha256'],best_checkpoint=bestpath,best_macro_nll=best,final_sha256=sha256(out/'final.pt'))
 except BaseException as error:
  import traceback
  report.update(status='FAIL',error=repr(error),traceback=traceback.format_exc());raise
 finally:atomic_json(out/'report.json',report)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--history-learning-rate',type=float,default=.001);p.add_argument('--complete-warmup',action='store_true');p.add_argument('--no-early-stopping',action='store_true');run(p.parse_args())
