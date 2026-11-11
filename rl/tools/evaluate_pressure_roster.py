"""Bounded native retention probe using the archived PPO5000 evaluation contract."""
from pathlib import Path
from contextlib import contextmanager
import os,sys,runpy,json,time,traceback,argparse
ROOT=Path('D:/github/SokuRL')
runpy.run_path(str(ROOT/'rl/run.py'))['configure']()
import numpy as np
import psutil,torch
from omegaconf import OmegaConf
import finetune_event_choice as evaluation
from event_bc import private_game,package,identity
from soku_rl.env import hisouten_env
from soku_rl.env.match import PlayerSetup
from soku_rl.rl.cross_teaching import OriginalGodPolicy
from soku_rl.rl.passive_opponents import PassiveOpponent
from soku_rl.rl.factual_history_ppo import FactualHistoryPPO,FactualHistoryView
from soku_rl.rl.fast_rollout import fast_runtime
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.settlement_labels import sha256,check_file
from soku_rl.rl.source_stream import atomic_json
from train_style_ppo import parent_reward
parser=argparse.ArgumentParser(description="Frozen PPO5000 roster retention; no optimizer updates.")
parser.add_argument('--character',type=int,choices=(1,5,16),required=True)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--seed-start',type=int,default=0)
parser.add_argument('--seed-count',type=int,default=10)
parser.add_argument('--capture-context',action='store_true')
parser.add_argument('--observation-intervention', choices=('none','danger_zero','enemy_id_history_zero'),
                    default='none', help='Frozen diagnostic only; transform policy inputs, never native state or rewards')
parser.add_argument('--completed-pressure-run',type=Path,
                    help='Evaluate its verified final.zip after a PASS pressure course; default is protected PPO5000')
args=parser.parse_args()
all_seeds=(2026123401,2026123417,2026123433,2026123459,2026123477,2026123493,2026123511,2026123529,2026123547,2026123563)
if not (0<=args.seed_start<10 and 1<=args.seed_count<=10-args.seed_start):raise ValueError('Invalid bounded seed range')
seeds=all_seeds[args.seed_start:args.seed_start+args.seed_count]
scripts_by_character={1:'01_marisa_main.ai',5:'05_youmu_main.ai',16:'16_chirno_main.ai'}
out=args.output.resolve()
if out.exists() or not out.is_relative_to(Path('P:/SokuRL/runs').resolve()):raise ValueError('Fresh P run required')
if psutil.virtual_memory().available<3*1024**3:raise RuntimeError('Less than3GiB free before additional native evaluator')
out.mkdir(parents=True)
for name in ('TEMP','TMP','TORCH_HOME','MPLCONFIGDIR','CUDA_CACHE_PATH'):
 f=out/name;f.mkdir();os.environ[name]=str(f)
torch.set_num_threads(1)
checkpoint=Path('P:/SokuRL/models/PPO5000_261110/model.zip');expected='5b0448620180c808a4013a0c574148be9bc61d47cabdde1e87f90ceb780435a2'
check_file(checkpoint,expected)
checkpoint_games=5000
if args.completed_pressure_run:
 course=args.completed_pressure_run.resolve()
 completed=json.loads((course/'report.json').read_text())
 if completed['status']!='PASS' or completed['total_training_games']!=completed['target']:
  raise ValueError('Only a completed, verified pressure course may be evaluated')
 checkpoint=course/'final.zip';expected=completed['final_sha256']
 check_file(checkpoint,expected)
 checkpoint_games+=completed['total_training_games']
source=Path('P:/SokuRL/runs/passive300-god100-to4700-20261110/extension4700-5900/extension-1-passive300')
parent=json.loads((source/'report.json').read_text());assert parent['cumulative_completed']==5000 and parent['status']=='PASS_TRAINING'
reward,binding=parent_reward(Path(parent['reward_binding']['source']).parent);assert binding==parent['reward_binding']
hisouten_env.CombatReward=reward
cfg=OmegaConf.to_container(OmegaConf.load(source/'environment.yaml'),resolve=True)
cfg['runtime'].update(game_directory=str(out/'game'),fixed_weather=None,fresh_reset=True,record_replays=False)
cfg['output']=str(out)
bridge=Path('P:/SokuRL/runs/fresh-reset-new-roles-20261108/build/Release/SokuRLBridge.dll');bridge_sha='47ede4332ddd484ffab880044291ef69a0a10293ee1c8dc380d174ffc6193157'
check_file(bridge,bridge_sha)
os.environ.update(SOKURL_GAME_DIR=str(out/'game'),SOKURL_ANIMATION_PLAYERS_ONLY='1',SOKURL_COMPACT_OBSERVATION='0',SOKURL_COMBAT_PROVENANCE_V10='1',SOKURL_WEATHER_HP_AUDIT='1',SOKURL_WEATHER_LOG_ROOT=str(out/'weather-records'))
for k in ('SOKURL_FAST_RESET_PROVIDER','SOKURL_ISOLATED_GAME_ROOT'):os.environ.pop(k,None)
report=dict(status='PREPARING',pid=os.getpid(),created=psutil.Process().create_time(),started=time.time(),checkpoint=str(checkpoint),checkpoint_sha256=expected,checkpoint_games=checkpoint_games,character=args.character,script=scripts_by_character[args.character],seeds=list(seeds),seats=[0,1],deterministic=True,training_updates=0,reward_binding=binding,observation_intervention=args.observation_intervention)
atomic_json(out/'report.json',report)
try:
 pins=identity();pins['files']['rl/tools/finetune_event_choice.py']=sha256(ROOT/'rl/tools/finetune_event_choice.py');pins['driver_sha256']=sha256(__file__)
 atomic_json(out/'identity.json',pins)
 model=FactualHistoryPPO.load(checkpoint,device='cpu');before=parameter_hash(model.policy);counters=(model.num_timesteps,model._n_updates)
 OmegaConf.save(OmegaConf.create(cfg),out/'environment.yaml')
 private_game(ROOT/'rl/runs/post-reboot-startup-20261101/game',out/'game',bridge=bridge)
 scripts=package(source/'environment.yaml')
 opponent=OriginalGodPolicy(scripts,scripts_by_character[args.character])
 original=evaluation.native_view
 @contextmanager
 def matchup(*view_args,**kwargs):
  with original(*view_args,**kwargs) as (raw,base,backend):
   raw.opponents=[opponent];raw.setups=[PlayerSetup(args.character,0,0)];raw.probabilities=np.asarray([1.])
   assert backend.identity['fresh_reset'] and backend.identity['fixed_weather'] is None
   base.audit_feedback=False
   for controller in base.controllers:controller.audit_feedback=False
   report.update(runtime_identity=backend.identity,status='EVALUATING');atomic_json(out/'report.json',report)
   view=FactualHistoryView(base)
   if args.observation_intervention!='none':
    from audit_danger_attention import intervene
    append=view._append
    def diagnostic_append(*a,**kw):
     return intervene(append(*a,**kw),args.observation_intervention)
    view._append=diagnostic_append
   yield raw,view,backend
 evaluation.native_view=matchup
 with fast_runtime():
  rows=evaluation.evaluate(model,cfg,out,'evaluation',seeds,scripts,capture_context=args.capture_context)
 assert len(rows)==2*len(seeds)
 assert parameter_hash(model.policy)==before and counters==(model.num_timesteps,model._n_updates)
 check_file(checkpoint,expected);check_file(out/'game/modules/SokuRLBridge/SokuRLBridge.dll',bridge_sha)
 for name,digest in pins['files'].items():check_file(ROOT/name,digest)
 report.update(resources_end=dict(available_bytes=psutil.virtual_memory().available,own_rss=psutil.Process().memory_info().rss),status='PASS_FROZEN_ROSTER',completed_games=len(rows),parameter_hash=before,counters=list(counters),dll_restored=True,source_unchanged=True,finished=time.time())
except BaseException:
 report.update(status='FAILED',error=traceback.format_exc(),finished=time.time());raise
finally:
 atomic_json(out/'report.json',report)
