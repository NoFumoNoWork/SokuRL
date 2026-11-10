"""Bounded four-lane pure PPO from the protected BC4200; P-storage only."""
import argparse,copy,csv,os,time,traceback
from pathlib import Path
import numpy as np
import psutil,torch
from omegaconf import OmegaConf
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.logger import configure
from event_bc import private_game,package,identity
from finetune_event_choice import native_view
from train_factual_churn_audit import FactualContractEnv,save_verified,DecisionCount,verify_transfer
from train_factual_history_bc import pin_sources
from train_response_window import zero_state
from train_action63 import AuditCallback
from soku_rl.rl.combat_branch_bc import ActualRecurrentHistory
from soku_rl.rl.response_window_ppo import ResponseCallback
from soku_rl.rl.factual_history_ppo import FactualHistoryView,initialize_factual_ppo,FactualHistoryPPO
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.settlement_labels import sha256,check_file
from soku_rl.rl.source_stream import atomic_json
from runtime_storage import native_output_allowed

ROOT=Path(__file__).resolve().parents[2]
BC=ROOT/'rl/runs/protected-checkpoints/BC_261105_4200/BC_261105_4200.pt'
BC_SHA='8f36329462dc5c9b05158173cd39a9f0c1ada484bf79c42705ce31e6106aaa71'
ENV=ROOT/'rl/runs/residual-gate-20261101/C50-gate50/environment.yaml'


class HardStarts:
    """Replay actual low-damage world/seat/opponent seed triples; no reward change."""
    def __init__(self,raw,rows,seed,probability=.7):
        if not rows or not 0<=probability<=1:raise ValueError('Explicit nonempty hard-start pool required')
        self.raw,self.rows,self.probability=raw,rows,probability
        self.rng=np.random.default_rng(seed);self.original=raw._reset_slots;self.counts=dict(hard=0,normal=0)
        raw._reset_slots=self.reset

    def reset(self,seeds):
        for lane,seed in seeds.items():
            old_rng,old_player=self.raw.rng,self.raw.player
            hard=bool(self.rng.random()<self.probability)
            if hard:
                row=self.rows[int(self.rng.integers(len(self.rows)))];seed=row['seed']
                self.raw.player=row['seat'];self.raw.rng=np.random.default_rng(seed^0x51A7)
            else:
                # Select a new seat independently of repeated low-score seed streams.
                self.raw.player=int(self.rng.integers(2))
            try:self.original({lane:seed})
            finally:self.raw.rng,self.raw.player=old_rng,old_player
            self.counts['hard' if hard else 'normal']+=1
            self.raw.episode_context[lane]['start_pool']='hard' if hard else 'normal'


def run(args):
    out=args.output.resolve()
    if not native_output_allowed(out) or out.exists():raise ValueError('Fresh P:/SokuRL/runs output required')
    if not 1<=args.games<=1000:raise ValueError('Budget1..1000 required')
    if any((p.info['name'] or '').lower()=='th123.exe' for p in psutil.process_iter(['name'])):raise RuntimeError('Existing game task still owns native resources')
    if psutil.virtual_memory().available<6*1024**3:raise RuntimeError('Insufficient available memory for four lanes plus reserve')
    out.mkdir(parents=True)
    for key in ('TEMP','TMP','TORCH_HOME','CUDA_CACHE_PATH','MPLCONFIGDIR'):
        path=out/key;path.mkdir();os.environ[key]=str(path)
    torch.set_num_threads(1);torch.manual_seed(args.seed)
    check_file(BC,BC_SHA)
    with (ROOT/'rl/runs/first-stage-bc-eval40-20261105/games.csv').open() as f:
        scores=list(csv.DictReader(f))
    hard=[dict(seed=int(r['seed']),seat=int(r['seat']),bc_damage=float(r['damage'])) for r in scores if float(r['damage'])<3000]
    cfg=OmegaConf.to_container(OmegaConf.load(ENV),resolve=True)
    reward=cfg['episode']['combat_reward']
    for key in ('damage_goal_win','damage_goal_milestone','damage_goal_second_milestone'):reward[key]=None
    cfg['runtime'].update(game_directory=str(out/'game'),fresh_reset=True,
        command=[str(ROOT/'.venv/python.exe'),'-B',str(ROOT/'rl/tools/rollout_worker.py')])
    cfg['output']=str(out)
    OmegaConf.save(OmegaConf.create(cfg),out/'environment.yaml')
    settings=OmegaConf.to_container(OmegaConf.load(ROOT/'rl/config/action63_lstm256.yaml'),resolve=True)['ppo']
    if args.smoke:settings.update(n_steps=8,batch_size=32,n_epochs=1)
    report=dict(status='PREPARING',pid=os.getpid(),started=time.time(),training_games=[],cycles=[],
        budget=args.games,lanes=4,checkpoint=str(BC),checkpoint_sha256=BC_SHA,bc_updates=0,churn=0,
        damage_milestone=False,settings=settings,hard_pool=hard,hard_probability=.7,
        actor_filter='executor continuations only; no extra stun screening',
        fixed_validation_used_for_training=False,sealed_test_used=False)
    atomic_json(out/'report.json',report)
    dll=None;dll_hash=None
    try:
        dummy=DummyVecEnv([FactualContractEnv]);model,actor=initialize_factual_ppo(BC,dummy,settings,args.seed)
        # Check exact Actor+LSTM transfer on factual current observations, no labelled data update.
        from soku_rl.rl.event_feature_store import game_episodes
        from soku_rl.rl.action_state_history_bc import attach_records
        from types import SimpleNamespace
        import json
        materials=Path('P:/SokuRL/datasets/god1600-20261105/bc1600-materials')
        entry=json.loads((materials/'all1600.json').read_text())['games'][0]
        receipt=json.loads((materials/'receipts'/(entry['game_id']+'.json')).read_text())
        check_file(materials/'history'/receipt['history']['sidecar'],receipt['history']['sha256'])
        with np.load(materials/'history'/receipt['history']['sidecar']) as z:records=z['records']
        def episodes(game):
            if game!=entry['game_id'] or entry['split']!='train':raise ValueError('Transfer probe must use training game')
            for ep in game_episodes(materials/'features',receipt['feature'],materials,entry):yield attach_records(ep,records)
        verify_transfer(model,actor,SimpleNamespace(episodes=episodes),entry['game_id'])
        report['initial_actor_lstm_critic_transfer_exact']=True
        model.policy.set_training_mode(False);actor.set_training_mode(False)
        report['initial_parameter_hash']=parameter_hash(model.policy)
        dummy.close();del actor
        current=out/'initial.zip';model=save_verified(model,current)
        source_files=pin_sources(out)
        pin=identity();pin['files'].update(source_files)
        for relative in list(pin['files']):
            source=ROOT/relative
            if source.is_relative_to(ROOT/'rl'):
                target=out/'code'/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes())
        atomic_json(out/'identity.json',pin)
        private_game(ROOT/'rl/runs/post-reboot-startup-20261101/game',out/'game')
        dll=out/'game/modules/SokuRLBridge/SokuRLBridge.dll';dll_hash=sha256(dll)
        os.environ.update(SOKURL_GAME_DIR=str(out/'game'),SOKURL_ANIMATION_PLAYERS_ONLY='1',SOKURL_COMPACT_OBSERVATION='0',SOKURL_COMBAT_PROVENANCE_V10='1')
        for key in ('SOKURL_FAST_RESET_PROVIDER','SOKURL_ISOLATED_GAME_ROOT'):os.environ.pop(key,None)
        scripts=package(ROOT/'rl/runs/event-bc-features-final-20261026/effective.yaml')
        phase=0;cap=10000
        while len(report['training_games'])<args.games:
            remaining=args.games-len(report['training_games']);lanes=4 if remaining>=4 else 1
            quota=remaining-3 if lanes==4 else remaining
            folder=out/f'phase-{phase}';folder.mkdir()
            with native_view(cfg,folder,'student',args.seed+phase,lanes,scripts) as (raw,base,backend):
                starts=HardStarts(raw,hard,args.seed+phase+101)
                view=FactualHistoryView(base)
                model=FactualHistoryPPO.load(current,env=view,device='cpu',force_reset=True)
                zero_state(model,lanes);model.set_logger(configure(str(folder/'scalars'),['csv']))
                response=ResponseCallback(base,narrow_stun=True,apply_response_filter=False)
                decisions=DecisionCount(response);audit=AuditCallback(folder,limit=quota)
                history=ActualRecurrentHistory();callbacks=CallbackList([history,response,decisions,audit])
                prefix=list(report['training_games'])
                while len(audit.episodes)<quota:
                    if len(report['cycles'])>=cap:raise RuntimeError('Finite rollout cap exceeded')
                    before=parameter_hash(model.policy);updates=model._n_updates;start=time.perf_counter()
                    model.learn(model.n_steps*lanes,callback=callbacks,reset_num_timesteps=False)
                    full=model.rollout_buffer.full
                    if full:
                        if parameter_hash(model.policy)==before:raise RuntimeError('PPO Actor did not update')
                        history.refresh(model)
                    elif parameter_hash(model.policy)!=before or model._n_updates!=updates:raise RuntimeError('Partial quota rollout changed policy')
                    report['training_games']=prefix+[dict(row,phase=phase) for row in audit.episodes]
                    if len(report['training_games'])>args.games:raise RuntimeError('Game budget exceeded')
                    report['cycles'].append(dict(games=len(report['training_games']),seconds=time.perf_counter()-start,
                        full_rollout=full,transitions=model.num_timesteps,updates=model._n_updates))
                    model.logger.dump(model.num_timesteps);model.save(folder/'latest.zip')
                    report.update(status='TRAINING',phase=phase,runtime_identity=backend.identity,starts=starts.counts)
                    atomic_json(out/'report.json',report)
                    if args.smoke:
                        report['status']='PASS_SMOKE';break
                    print('PPO',len(report['training_games']),len(report['cycles']),flush=True)
                current=folder/'final.zip';model=save_verified(model,current)
            if sha256(dll)!=dll_hash:raise RuntimeError('DLL restoration mismatch')
            if args.smoke:break
            phase+=1
        final=save_verified(model,out/'final.zip')
        for relative,digest in pin['files'].items():check_file(ROOT/relative,digest)
        report.update(status='PASS_SMOKE' if args.smoke else 'PASS_TRAINING',finished=time.time(),
            final_sha256=sha256(out/'final.zip'),actual_games=len(report['training_games']))
        if not args.smoke and len(report['training_games'])!=args.games:raise RuntimeError('Incomplete training budget')
    except BaseException:
        report.update(status='FAIL',error=traceback.format_exc(),finished=time.time());raise
    finally:
        if dll is not None:report['dll_restored']=sha256(dll)==dll_hash
        atomic_json(out/'report.json',report)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--games',type=int,default=1000);p.add_argument('--seed',type=int,default=20261107)
    p.add_argument('--smoke',action='store_true');run(p.parse_args())
