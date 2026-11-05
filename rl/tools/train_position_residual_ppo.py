"""Five frozen native games, then100 pure PPO games from learned1506 BC."""
from pathlib import Path
from contextlib import contextmanager
from collections import Counter
import argparse,os,time,json,hashlib,shutil,traceback
import numpy as np
import torch
from gymnasium import spaces,Env
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.logger import configure
from omegaconf import OmegaConf
from event_bc import private_game,package,identity
from finetune_event_choice import native_view,terminal_row,evaluation_contract
from train_action63 import AuditCallback
from train_response_window import zero_state
from soku_rl.rl.position_residual_ppo import (PositionResidualPPO,PositionHistoryView,
    initialize_from_bc,CONTRACT)
from soku_rl.rl.combat_branch_bc import ActualRecurrentHistory
from soku_rl.rl.frame_decisions import NativeDurationCallback
from soku_rl.rl.policy_context_log import PolicyContextLog,KINDS
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.source_training import tree_equal
from soku_rl.rl.source_stream import atomic_json

ROOT=Path(__file__).resolve().parents[2]
BC=ROOT/'rl/runs/position-actor-residual-bc-20261102/train'
TEMPLATE=ROOT/'rl/runs/post-reboot-startup-20261101/game'
BASE_CONFIG=ROOT/'rl/runs/residual-gate-20261101/C50-gate50/environment.yaml'
HASH='a5396922bac9b19e9ecd6111ae8d016b0573e035875c03029df74c22d4b0abd0'
PROTECTED=[ROOT/'rl/runs/protected-checkpoints/cp_bc_hitguard_20261029_a5396922/model.zip',ROOT/'rl/runs/hit-guard-training3-20261028/bc/epoch-001.zip']
PAIRS=[(2026102801+(i//2)*1009,i%2) for i in range(5)]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))

class ContractEnv(Env):
    observation_space=spaces.Box(-np.inf,np.inf,(1506,),np.float32)
    action_space=spaces.Discrete(63)
    def reset(self,seed=None,options=None):raise RuntimeError('Contract-only environment cannot collect data')
    def step(self,action):raise RuntimeError('No synthetic PPO rollout')

class PositionContextLog(PolicyContextLog):
    """Reuse publication/event format, accepting the explicit1506 input contract."""
    def _on_step(self):
        obs=self.locals['obs_tensor'].detach().cpu().numpy().copy()
        actions=np.asarray(self.locals['actions']).reshape(-1).copy()
        dones=np.asarray(self.locals['dones']).copy()
        if obs.shape!=(self.model.n_envs,1506):raise ValueError('Explicit1506 context log required')
        index=len(self.rows)
        self.rows.append((obs,actions,self.model._last_episode_starts.copy(),dones))
        for lane,info in enumerate(self.locals['infos']):
            self.events.write(json.dumps(dict(step=index,lane=lane,frame_after=info['frame'],
                learner_seat=info['learner_seat'],segment=info['segment'],
                events=[e for f in info['decision_frame_infos'] for e in f['native_combat_events'] if e['kind'] in KINDS]))+'\n')
        return True

@contextmanager
def history_view(cfg,out,role,seed,lanes,scripts):
    with native_view(cfg,out,role,seed,lanes,scripts) as(raw,original,backend):
        wrapped=PositionHistoryView(original)
        try:yield raw,wrapped,backend
        finally:original.frame_observer=None

def five_games(model,cfg,out,phase,scripts,report):
    before=parameter_hash(model.policy);counts=(model.num_timesteps,model._n_updates)
    rows=[]
    with history_view(cfg,out,phase,PAIRS[0][0],1,scripts) as(raw,view,backend):
        raw.auto_reset=False;model.policy.set_training_mode(False)
        report['evaluation_runtime_identity']=backend.identity
        for seed,seat in PAIRS:
            raw.player=seat;raw.rng=np.random.default_rng(seed^0x51A7);view.seed(seed)
            obs=view.reset();memory=None;starts=np.ones(1,bool);choices=Counter()
            observations=[];actions_log=[];began=time.perf_counter()
            if obs[:,1481:].any():raise RuntimeError('New bout inherited position history')
            for decision in range(cfg['episode']['max_frames']):
                observations.append(obs[0].copy())
                actions,memory=model.predict(obs,state=memory,episode_start=starts,deterministic=True)
                choices[int(actions[0])]+=1;actions_log.append(int(actions[0]))
                obs,_,dones,infos=view.step(actions);starts=dones
                if decision%128==0:
                    atomic_json(out/'live.json',dict(phase=phase,completed_games=len(rows),seed=seed,
                        seat=seat,frame=infos[0]['frame'],position_samples=view.position_samples))
                if dones[0]:
                    row=dict(terminal_row(infos[0]),seed=seed,seat=seat,decisions=decision+1,
                        actions=dict(choices),seconds=time.perf_counter()-began)
                    rows.append(row)
                    folder=out/(phase+'-context');folder.mkdir(exist_ok=True)
                    np.savez_compressed(folder/f'game-{len(rows)-1:03d}.npz',obs=np.stack(observations),
                                        actions=np.asarray(actions_log,np.int64))
                    atomic_json(out/(phase+'.json'),dict(status='RUNNING',games=rows));break
            else:raise RuntimeError('Existing explicit native horizon exceeded')
    if parameter_hash(model.policy)!=before or counts!=(model.num_timesteps,model._n_updates):
        raise RuntimeError('Frozen evaluation modified model')
    result=dict(status='PASS_FROZEN_NATIVE_EVALUATION',games=rows,parameter_hash=before,
        evaluation_contract=evaluation_contract(cfg),deterministic=True,teacher_controls_student=False,
        training_games=0,policy_updates=0,mean_damage=float(np.mean([r['reward_parts']['damage_dealt'] for r in rows])),
        mean_damage_taken=float(np.mean([r['reward_parts']['damage_taken'] for r in rows])),
        wins=sum(r['outcome']==f"p{r['seat']+1}_win" for r in rows))
    atomic_json(out/(phase+'.json'),result)
    return result

def run(a):
    import psutil
    out=a.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs'):raise ValueError('Fresh project-local output required')
    if any((p.info['name'] or '').lower()=='th123.exe' for p in psutil.process_iter(['name'])):
        raise RuntimeError('Existing game process ownership must be resolved')
    out.mkdir()
    for key in ('TEMP','TMP','MPLCONFIGDIR','TORCH_HOME','CUDA_CACHE_PATH'):
        p=out/key;p.mkdir();os.environ[key]=str(p)
    torch.set_num_threads(1);torch.manual_seed(a.seed);np.random.seed(a.seed)
    report=dict(status='PREPARING',schema=CONTRACT,pid=os.getpid(),started=time.time(),seed=a.seed,
        training_target=100,training_games=[],cycles=[],evaluation_pairs=PAIRS,
        teacher_controls_student=False,reference_loss=False,BC_updates=0,sealed_test_used=False,
        optimizer='fresh Adam from BC; all policy parameters trainable',smoke=a.smoke,
        safety_rollout_cap=512,actor_history='past6/12/24/36/60F; per-native-frame cache; no duplicate0F',
        critic='original1481 input; separate original Critic LSTM; no added history channel')
    dll=None;digest=None
    try:
        bc=read(BC/'report.json');checkpoint=BC/bc['best_checkpoint'];checkpoint_sha=sha(checkpoint)
        if bc['status']!='PASS_POSITION_HISTORY_BC' or not all(sha(p)==HASH for p in PROTECTED):raise ValueError('BC/protected identity failure')
        for f,h in read(BC/'identity.json')['files'].items():
            if sha(ROOT/f)!=h:raise ValueError('BC source changed: '+f)
        settings=OmegaConf.to_container(OmegaConf.load(ROOT/'rl/config/action63_lstm256.yaml'),resolve=True)['ppo']
        dummy=DummyVecEnv([ContractEnv]);model,actor,payload=initialize_from_bc(checkpoint,dummy,settings,a.seed)
        model.policy.set_training_mode(False);actor.set_training_mode(False)
        # Strict tensor equality covers every original BC block and the learned historyMLP.
        for k,v in actor.base.state_dict().items():assert torch.equal(v,model.policy.state_dict()[k])
        for k,v in actor.history_encoder.state_dict().items():assert torch.equal(v,model.policy.history_encoder.state_dict()[k])
        model.save(out/'initial.zip');restored=PositionResidualPPO.load(out/'initial.zip',device='cpu')
        assert tree_equal(model.policy.optimizer.state_dict(),restored.policy.optimizer.state_dict())
        assert parameter_hash(model.policy)==parameter_hash(restored.policy)
        del actor,payload;dummy.close()
        frozen=identity();files=['rl/tools/train_position_residual_ppo.py','rl/src/soku_rl/rl/position_residual_ppo.py',
            'rl/src/soku_rl/rl/position_actor_residual_bc.py','rl/src/soku_rl/rl/position_history.py',
            'rl/src/soku_rl/rl/combat_branch_bc.py','rl/src/soku_rl/rl/policy_context_log.py',
            'rl/src/soku_rl/rl/frame_decisions.py','rl/tools/finetune_event_choice.py','rl/tools/train_takeover.py']
        for f in files:frozen['files'][f]=sha(ROOT/f)
        for f,h in frozen['files'].items():
            if f.startswith('rl/'):
                p=out/'code'/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/f,p);assert sha(p)==h
        atomic_json(out/'identity.json',frozen)
        report.update(BC_checkpoint=str(checkpoint),BC_sha256=checkpoint_sha,settings=settings,
            exact_BC_policy_transfer=True,initial_parameter_hash=parameter_hash(model.policy),identity=frozen)
        cfg=OmegaConf.to_container(OmegaConf.load(BASE_CONFIG),resolve=True)
        cfg['output']=str(out);cfg['runtime'].update(game_directory=str(out/'game'),fresh_reset=True,
            command=[str(ROOT/'.venv/python.exe'),'-B',str(ROOT/'rl/tools/rollout_worker.py')])
        OmegaConf.save(OmegaConf.create(cfg),out/'environment.yaml')
        private_game(TEMPLATE,out/'game');dll=out/'game/modules/SokuRLBridge/SokuRLBridge.dll';digest=sha(dll)
        os.environ.update(SOKURL_GAME_DIR=str(out/'game'),SOKURL_ANIMATION_PLAYERS_ONLY='1',
            SOKURL_COMPACT_OBSERVATION='0',SOKURL_COMBAT_PROVENANCE_V10='1')
        for k in ('SOKURL_FAST_RESET_PROVIDER','SOKURL_ISOLATED_GAME_ROOT'):os.environ.pop(k,None)
        scripts=package(ROOT/'rl/runs/event-bc-features-final-20261026/effective.yaml')
        atomic_json(out/'report.json',report)
        if a.smoke:
            with history_view(cfg,out,'frozen-smoke',a.seed,1,scripts) as(raw,view,backend):
                raw.auto_reset=False;obs=view.reset();memory=None;starts=np.ones(1,bool)
                for _ in range(20):
                    actions,memory=model.predict(obs,state=memory,episode_start=starts,deterministic=True)
                    obs,_,starts,infos=view.step(actions)
                    if starts.any():raise RuntimeError('Unexpected terminal in bounded frozen smoke')
                assert obs[0,1501:].all() and view.position_samples==80
                view.reset();assert not view.rings[0].vector().any()
                report['runtime_identity']=backend.identity
            report.update(status='PASS_FROZEN_NATIVE_HISTORY_SMOKE',training_games=[],finished=time.time())
        else:
            report['status']='EVALUATING_FIVE_BEFORE';atomic_json(out/'report.json',report)
            report['before']=five_games(model,cfg,out,'before',scripts,report)
            assert sha(dll)==digest
            report['status']='FIVE_COMPLETE_STARTING_PPO';atomic_json(out/'report.json',report)
            current=out/'initial.zip';remaining=100;phase=0;cycles=0
            while remaining:
                lanes=2 if phase==0 else 1;quota=99 if lanes==2 else remaining
                prefix=list(report['training_games']);folder=out/f'phase-{phase}';folder.mkdir()
                with history_view(cfg,folder,'student',a.seed+phase,lanes,scripts) as(raw,view,backend):
                    model=PositionResidualPPO.load(current,env=view,device='cpu',force_reset=True)
                    check=PositionResidualPPO.load(current,device='cpu')
                    assert tree_equal(model.policy.optimizer.state_dict(),check.policy.optimizer.state_dict());del check
                    zero_state(model,lanes);torch.manual_seed(a.seed+phase);np.random.seed(a.seed+phase)
                    model.set_logger(configure(str(folder/'scalars'),['csv']))
                    history=ActualRecurrentHistory();audit=AuditCallback(folder,limit=quota)
                    callback=CallbackList([NativeDurationCallback(),history,
                        PositionContextLog(folder/'policy-context',training_tensors=True),audit])
                    report.update(status='TRAINING',phase=phase,runtime_identity=backend.identity)
                    atomic_json(out/'report.json',report)
                    while len(audit.episodes)<quota:
                        if cycles>=512:raise RuntimeError('Finite rollout cap reached')
                        begin=time.perf_counter();old=parameter_hash(model.policy);updates=model._n_updates
                        model.learn(model.n_steps*lanes,callback=callback,reset_num_timesteps=False)
                        elapsed=time.perf_counter()-begin;full=model.rollout_buffer.full
                        refresh=time.perf_counter()
                        if full:
                            if parameter_hash(model.policy)==old:raise RuntimeError('PPO did not update')
                            history.refresh(model)
                        elif parameter_hash(model.policy)!=old or model._n_updates!=updates:
                            raise RuntimeError('Partial final rollout updated policy')
                        report['training_games']=prefix+[dict(g,phase=phase) for g in audit.episodes]
                        if len(report['training_games'])>100:raise RuntimeError('Training budget exceeded')
                        model.logger.dump(model.num_timesteps)
                        report['cycles'].append(dict(cycle=cycles,phase=phase,full_rollout=full,
                            learn_seconds=elapsed,history_refresh_seconds=time.perf_counter()-refresh,
                            transitions=model.num_timesteps,ppo_updates=model._n_updates,
                            training_games=len(report['training_games']),native_frames=view.native_frames.tolist()))
                        model.save(folder/'latest.zip');atomic_json(out/'report.json',report);cycles+=1
                    remaining=100-len(report['training_games']);model.save(folder/'final.zip');current=folder/'final.zip'
                assert sha(dll)==digest;phase+=1
            assert len(report['training_games'])==100
            model.save(out/'final.zip');restored=PositionResidualPPO.load(out/'final.zip',device='cpu')
            assert parameter_hash(restored.policy)==parameter_hash(model.policy)
            assert tree_equal(model.policy.optimizer.state_dict(),restored.policy.optimizer.state_dict())
            report['status']='EVALUATING_FIVE_AFTER';atomic_json(out/'report.json',report)
            report['after']=five_games(restored,cfg,out,'after',scripts,report)
            report.update(status='PASS_POSITION_RESIDUAL_PPO100',finished=time.time(),final_sha256=sha(out/'final.zip'),
                checkpoint_optimizer_restore=True,ppo_updates=model._n_updates,transitions=model.num_timesteps)
        assert sha(checkpoint)==checkpoint_sha and sha(dll)==digest and all(sha(p)==HASH for p in PROTECTED)
        assert all(sha(ROOT/f)==h for f,h in frozen['files'].items())
        report.update(private_dll_restored=True,protected_BC_unchanged=True,source_pins_unchanged=True)
    except BaseException as error:
        report.update(status='FAIL',error=repr(error),traceback=traceback.format_exc(),finished=time.time());raise
    finally:
        if dll is not None:report['private_dll_restored']=sha(dll)==digest
        atomic_json(out/'report.json',report)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=2026110301);p.add_argument('--smoke',action='store_true')
    run(p.parse_args())
