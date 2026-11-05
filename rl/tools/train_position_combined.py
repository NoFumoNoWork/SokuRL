"""Fresh same1506BC -> fixedC/narrow-stun100; retain pure100 as control."""
from pathlib import Path
import argparse,os,time,json,shutil,traceback
import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.logger import configure
from omegaconf import OmegaConf
from event_bc import private_game,package,identity
from train_position_residual_ppo import (ContractEnv,PositionContextLog,history_view,
    five_games,BC,TEMPLATE,BASE_CONFIG,PROTECTED,HASH,ROOT,sha,read)
from finetune_event_choice import evaluation_contract,native_view
from train_hit_guard import Data,DATASET,FEATURES
from train_action63 import AuditCallback
from train_response_window import zero_state
from soku_rl.rl.position_reference_ppo import (PositionCombinedPPO,initialize_combined,
    PositionData,FixedPositionReference,CONTRACT,FIXED_FACTOR)
from soku_rl.rl.response_window_ppo import ResponseCallback
from soku_rl.rl.ppo_reference import ReferenceConfig
from soku_rl.rl.teacher_churn import TeacherChurnConfig,sample_teacher_churn
from soku_rl.rl.combat_branch_bc import ActualRecurrentHistory
from soku_rl.rl.frame_decisions import NativeDurationCallback
from soku_rl.rl.recurrent_action63 import causal_actor_distribution
from soku_rl.rl.source_training import tree_equal
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.no_position_control import initialize_control,NoPositionReference,CONTRACT as CONTROL_CONTRACT
from soku_rl.rl.response_window_ppo import ResponsePPO
from soku_rl.rl.policy_context_log import PolicyContextLog
from evaluate_control_five import evaluate_five
from gymnasium import spaces

PURE=ROOT/'rl/runs/position-residual-ppo-20261103/formal'
PREP=ROOT/'rl/runs/position-history-bc-prep-20261102/data'
CONFIG=ROOT/'rl/config/position_combined_ppo.yaml'
CONTROL_CONFIG=ROOT/'rl/config/no_position_combined_ppo.yaml'

class ControlContractEnv(ContractEnv):
    observation_space=spaces.Box(-np.inf,np.inf,(1481,),np.float32)

class CombinedContextLog(PositionContextLog):
    def _publish(self,complete):
        if complete and self.events is not None:
            buffer=self.model.rollout_buffer
            if not buffer.credit_ready:raise RuntimeError('Actor mask missing before export')
            np.savez_compressed(self.folder/f'rollout-{self.sequence:05d}.actor-mask.npz',
                                actor_keep=buffer.actor_keep.copy())
        super()._publish(complete)

class ControlContextLog(CombinedContextLog):
    _on_step=PolicyContextLog._on_step

def reference_config():
    spec=OmegaConf.to_container(OmegaConf.load(ROOT/'rl/config/ppo_reference.yaml'),resolve=True)
    spec['bank']=str((ROOT/spec['bank']).resolve())
    return ReferenceConfig(**spec)

def verify_joint(model,ref,folder,stem='final'):
    if type(model) not in (PositionCombinedPPO,ResponsePPO) or type(ref) not in (FixedPositionReference,NoPositionReference):
        raise ValueError('Explicit matched algorithm/reference pair required')
    other=type(model).load(folder/(stem+'.zip'),device='cpu')
    if parameter_hash(other.policy)!=parameter_hash(model.policy):raise RuntimeError('Policy restore mismatch')
    if not tree_equal(other.policy.optimizer.state_dict(),model.policy.optimizer.state_dict()):raise RuntimeError('PPO Adam restore mismatch')
    replacement=type(ref)(other,ref.data,ref.config,reference=ref.reference)
    replacement.restore(folder,stem)
    if not tree_equal(replacement.bc.optimizer.state_dict(),ref.bc.optimizer.state_dict()):raise RuntimeError('Reference SGD restore mismatch')
    if replacement.cycles!=ref.cycles or replacement.frames_seen!=ref.frames_seen:raise RuntimeError('Reference counters lost')
    return other

def run(a):
    import psutil
    churn_config=TeacherChurnConfig(coefficient=getattr(a,'teacher_churn_coef',0.),
        log_mass_margin=getattr(a,'teacher_churn_log_margin',0.))
    out=a.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs'):raise ValueError('Fresh project-local output required')
    if any((p.info['name'] or '').lower()=='th123.exe' for p in psutil.process_iter(['name'])):raise RuntimeError('Existing game ownership unresolved')
    out.mkdir()
    for key in ('TEMP','TMP','MPLCONFIGDIR','TORCH_HOME','CUDA_CACHE_PATH'):
        p=out/key;p.mkdir();os.environ[key]=str(p)
    torch.set_num_threads(1);torch.manual_seed(a.seed);np.random.seed(a.seed)
    no_history=a.without_position_history
    algorithm=ResponsePPO if no_history else PositionCombinedPPO
    reference_type=NoPositionReference if no_history else FixedPositionReference
    view_factory=native_view if no_history else history_view
    evaluator=evaluate_five if no_history else five_games
    config_path=CONTROL_CONFIG if no_history else CONFIG
    initializer=initialize_control if no_history else initialize_combined
    report=dict(status='PREPARING',schema=CONTROL_CONTRACT if no_history else CONTRACT,pid=os.getpid(),started=time.time(),seed=a.seed,
        training_games=[],cycles=[],training_target=100,smoke=a.smoke,
        enabled=['original1481 common BC weights, no position branch' if no_history else 'Actor position residual1506','fixedC source sets+neighbors','narrow stun Actor filter','actual LSTM history refresh'],
        reference_factor=FIXED_FACTOR,automatic_reference_decay=False,teacher_controls_student=False,
        online_teacher_queries=0,sealed_test_used=False,optimizer='fresh Adam from same BC; separate reference SGD',
        teacher_churn=dict(coefficient=churn_config.coefficient,log_mass_margin=churn_config.log_mass_margin,
            window=churn_config.window,max_nodes=churn_config.max_nodes,
            source='Recorded training-split GodAI choices; frozen pre-PPO student mass on agreed sets'),
        milestones=[],evaluation='same five world/seat/opponent seeds as pure100',reward='unchanged HP+terminal')
    dll=None;dll_hash=None
    try:
        bc=read(BC/'report.json');checkpoint=BC/bc['best_checkpoint'];bc_hash=sha(checkpoint)
        if bc['status']!='PASS_POSITION_HISTORY_BC' or not all(sha(p)==HASH for p in PROTECTED):raise ValueError('Protected BC identity failed')
        changes={}
        for f,h in read(BC/'identity.json')['files'].items():
            if sha(BC/'code'/f)!=h:raise RuntimeError('BC historical source snapshot changed')
            current=sha(ROOT/f)
            if current!=h:
                if Path(f).name!='recurrent_action63.py':raise RuntimeError('Unapproved BC source migration: '+f)
                changes[f]=dict(historical=h,current=current,scope='SequenceActorBC explicit1506 interface only; inference tested identical')
        pure=read(PURE/'report.json')
        if pure['status']!='PASS_POSITION_RESIDUAL_PPO100' or pure['BC_sha256']!=bc_hash:raise ValueError('Pure control is not completed matching BC source')
        settings=OmegaConf.to_container(OmegaConf.load(ROOT/'rl/config/action63_lstm256.yaml'),resolve=True)['ppo']
        if settings!=pure['settings']:raise RuntimeError('PPO hyperparameters differ from pure100')
        contract=OmegaConf.to_container(OmegaConf.load(config_path),resolve=True)
        if contract['reference']['fixed_factor']!=FIXED_FACTOR or contract['reference']['automatic_decay']:raise ValueError('Reference schedule not fixed')
        dummy=DummyVecEnv([ControlContractEnv if no_history else ContractEnv]);model,actor,_=initializer(checkpoint,dummy,settings,a.seed)
        model.policy.set_training_mode(False);actor.set_training_mode(False)
        with np.load(PURE/'before-context/game-000.npz') as q:x=torch.tensor(q['obs'][:128,:1481] if no_history else q['obs'][:128])
        starts=torch.zeros(len(x));starts[0]=1;zero=lambda:tuple(torch.zeros(1,1,256) for _ in range(2))
        with torch.no_grad():
            old=causal_actor_distribution(actor.base if no_history else actor,x,zero(),starts)[0].distribution.probs.clone()
            now=causal_actor_distribution(model.policy,x,zero(),starts)[0].distribution.probs
            if not torch.equal(old,now):raise RuntimeError('Initial learned history BC policy changed')
            if not torch.equal(actor.base.predict_values(x[:,:1481],zero(),starts),model.policy.predict_values(x,zero(),starts)):
                raise RuntimeError('Initial Critic changed')
        del actor;dummy.close()
        base=Data();base.reference_identity=dict(dataset_sha256=sha(DATASET),features_sha256=sha(FEATURES/'report.json'))
        data=base if no_history else PositionData(base,PREP);cfg_ref=reference_config();ref=reference_type(model,data,cfg_ref)
        report.update(BC_checkpoint=str(checkpoint),BC_sha256=bc_hash,settings=settings,
            exact_BC_policy_and_Critic_identity=not no_history,common_BC_weights_identical=True,
            position_branch_removed=no_history,observation_width=1481 if no_history else 1506,
            initial_parameter_hash=parameter_hash(model.policy),
            source_compatibility_changes=changes,reference_identity=ref.identity,pure_control=str(PURE),
            recovery='Joint model/Adam/reference checkpoint verified at completed phase boundaries; no native mid-bout resume')
        frozen=identity()
        files=['rl/tools/train_position_combined.py','rl/config/position_combined_ppo.yaml','rl/config/ppo_reference.yaml',
            'rl/config/no_position_combined_ppo.yaml','rl/src/soku_rl/rl/no_position_control.py','rl/tools/evaluate_control_five.py',
            'rl/config/action63_lstm256.yaml','rl/src/soku_rl/rl/position_reference_ppo.py',
            'rl/src/soku_rl/rl/position_residual_ppo.py','rl/src/soku_rl/rl/position_actor_residual_bc.py',
            'rl/src/soku_rl/rl/position_history.py','rl/src/soku_rl/rl/position_history_bc.py',
            'rl/src/soku_rl/rl/response_window_ppo.py','rl/src/soku_rl/rl/ppo_reference.py',
            'rl/src/soku_rl/rl/teacher_churn.py',
            'rl/src/soku_rl/rl/reference_retention.py','rl/src/soku_rl/rl/combat_branch_bc.py',
            'rl/src/soku_rl/rl/decision_retrieval.py','rl/src/soku_rl/rl/event_feature_store.py',
            'rl/src/soku_rl/rl/danger_tokens.py','rl/src/soku_rl/rl/state_residual.py',
            'rl/src/soku_rl/rl/position_history_encoder.py','rl/tools/train_hit_guard.py',
            'rl/tools/train_action63.py','rl/src/soku_rl/rl/event_choice.py',
            'rl/src/soku_rl/rl/policy_context_log.py','rl/tools/train_position_residual_ppo.py',
            'rl/tools/finetune_event_choice.py','rl/tools/train_takeover.py']
        for f in files:frozen['files'][f]=sha(ROOT/f)
        for f,h in frozen['files'].items():
            if f.startswith('rl/') or f.startswith('rl\\'):
                p=out/'code'/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/f,p)
                if sha(p)!=h:raise RuntimeError('Source snapshot mismatch')
        atomic_json(out/'identity.json',frozen);report['identity']=frozen
        model.save(out/'initial.zip');ref.save(out,'initial')
        cfg=OmegaConf.to_container(OmegaConf.load(BASE_CONFIG),resolve=True)
        cfg['output']=str(out);cfg['runtime'].update(game_directory=str(out/'game'),fresh_reset=True,
            command=[str(ROOT/'.venv/python.exe'),'-B',str(ROOT/'rl/tools/rollout_worker.py')])
        cfg['position_combined_policy']=contract
        before=read(PURE/'before.json')
        if (not no_history and before['parameter_hash']!=parameter_hash(model.policy)) or before['evaluation_contract']!=evaluation_contract(cfg):
            raise RuntimeError('Cannot reuse frozen before evaluation')
        if not no_history:
            shutil.copyfile(PURE/'before.json',out/'before.json')
            report.update(before=before,before_reused_from=dict(path=str(PURE/'before.json'),sha256=sha(PURE/'before.json'),
                reason='Exact same full initial Actor/Critic/history weights and runtime/evaluation contract; filter/reference only train'))
        OmegaConf.save(OmegaConf.create(cfg),out/'environment.yaml')
        private_game(TEMPLATE,out/'game');dll=out/'game/modules/SokuRLBridge/SokuRLBridge.dll';dll_hash=sha(dll)
        os.environ.update(SOKURL_GAME_DIR=str(out/'game'),SOKURL_ANIMATION_PLAYERS_ONLY='1',
            SOKURL_COMPACT_OBSERVATION='0',SOKURL_COMBAT_PROVENANCE_V10='1')
        for key in ('SOKURL_FAST_RESET_PROVIDER','SOKURL_ISOLATED_GAME_ROOT'):os.environ.pop(key,None)
        scripts=package(ROOT/'rl/runs/event-bc-features-final-20261026/effective.yaml')
        if no_history:
            if a.smoke:raise ValueError('Control uses frozen before-five and first in-budget full rollout as native gate; no discarded training smoke')
            if a.history_trajectory_report is None:raise ValueError('Matched history trajectory report required')
            history_trajectory=read(a.history_trajectory_report)
            if history_trajectory['status']!='PASS_HISTORY_FIVE_POINT_TRAJECTORY':raise ValueError('History trajectory not completed')
            report['status']='EVALUATING_CONTROL_ZERO';atomic_json(out/'report.json',report)
            report['before']=evaluator(model,cfg,out,'before',scripts,report)
            report['matched_history_trajectory']=dict(path=str(a.history_trajectory_report),sha256=sha(a.history_trajectory_report))
            if sha(dll)!=dll_hash:raise RuntimeError('Before evaluation deployment not restored')
        report['status']='STARTING_NATIVE';atomic_json(out/'report.json',report)
        current=out;stem='initial';phase=0;cycles=0;remaining=100
        while remaining:
            lanes=2 if phase==0 else 1;quota=None if a.smoke else (99 if lanes==2 else remaining)
            folder=out/f'phase-{phase}';folder.mkdir();prefix=list(report['training_games'])
            with view_factory(cfg,folder,'student',a.seed+phase,lanes,scripts) as(raw,view,backend):
                model=algorithm.load(current/(stem+'.zip'),env=view,device='cpu',force_reset=True)
                check=algorithm.load(current/(stem+'.zip'),device='cpu')
                if not tree_equal(check.policy.optimizer.state_dict(),model.policy.optimizer.state_dict()):raise RuntimeError('Phase Adam changed')
                del check
                ref=reference_type(model,data,cfg_ref,reference=ref.reference);ref.restore(current,stem)
                zero_state(model,lanes);torch.manual_seed(a.seed+phase);np.random.seed(a.seed+phase)
                model.set_logger(configure(str(folder/'scalars'),['csv']))
                history=ActualRecurrentHistory();audit=AuditCallback(folder,limit=quota)
                response=ResponseCallback(view if no_history else view.venv,narrow_stun=True)
                callback=CallbackList([NativeDurationCallback(),history,response,
                    (ControlContextLog if no_history else CombinedContextLog)(folder/'policy-context',training_tensors=True),audit])
                origin=ref.frames_seen
                report.update(status='TRAINING',phase=phase,runtime_identity=backend.identity)
                atomic_json(out/'report.json',report)
                while quota is None or len(audit.episodes)<quota:
                    if cycles>=512:raise RuntimeError('Finite512rollout cap reached')
                    started=time.perf_counter();frames=origin+int(view.native_frames.sum())
                    preparation=ref.prepare_cycle(frames);old_hash=parameter_hash(model.policy);updates=model._n_updates
                    churn = sample_teacher_churn(data,churn_config,a.seed,model.num_timesteps) if churn_config.coefficient else None
                    model.teacher_churn_batch = churn
                    model.teacher_churn_report = None
                    t=time.perf_counter()
                    try:
                        model.learn(model.n_steps*lanes,callback=callback,reset_num_timesteps=False)
                    finally:
                        del model.teacher_churn_batch
                    churn_report = model.teacher_churn_report
                    del model.teacher_churn_report
                    learn_seconds=time.perf_counter()-t;full=model.rollout_buffer.full
                    if churn_config.coefficient and churn_report is None:
                        churn_report = dict(protected=0,reason='NO_ADMITTED_TEACHER_NODE' if churn is None else 'PARTIAL_QUOTA_TAIL')
                    if full:
                        if parameter_hash(model.policy)==old_hash:raise RuntimeError('PPO did not update')
                        repair=ref.update(origin+int(view.native_frames.sum()))
                        t=time.perf_counter();history.refresh(model);refresh_seconds=time.perf_counter()-t
                        mask=response.summaries[-1]
                        if not mask['filter_applied']:raise RuntimeError('Narrow Actor mask not applied')
                    else:
                        if parameter_hash(model.policy)!=old_hash or model._n_updates!=updates:raise RuntimeError('Partial final rollout changed policy')
                        ref.advance(origin+int(view.native_frames.sum()));repair=ref.cancel_pending('PARTIAL_QUOTA_TAIL')
                        refresh_seconds=0.;mask=None
                    report['training_games']=prefix+[dict(g,phase=phase) for g in audit.episodes]
                    if len(report['training_games'])>100:raise RuntimeError('100game budget exceeded')
                    report['cycles'].append(dict(cycle=cycles,phase=phase,full_rollout=full,
                        seconds=time.perf_counter()-started,learn_seconds=learn_seconds,history_refresh_seconds=refresh_seconds,
                        transitions=model.num_timesteps,ppo_updates=model._n_updates,completed_games=len(report['training_games']),
                        response_mask=mask,reference_preparation=preparation,reference=repair,
                        teacher_churn=churn_report))
                    model.logger.dump(model.num_timesteps);model.save(folder/'latest.zip');ref.save(folder,'latest')
                    for milestone in (25,50,75):
                        if len(report['training_games'])>=milestone and not any(v['milestone']==milestone for v in report['milestones']):
                            save=out/f'milestone-{milestone}';save.mkdir();model.save(save/'model.zip');ref.save(save,'model')
                            report['milestones'].append(dict(milestone=milestone,actual_completed_games=len(report['training_games']),
                                checkpoint=str(save/'model.zip'),parameter_hash=parameter_hash(model.policy),
                                transitions=model.num_timesteps,ppo_updates=model._n_updates))
                    atomic_json(out/'report.json',report);cycles+=1
                    if a.smoke:break
                remaining=100-len(report['training_games']);model.save(folder/'final.zip');ref.save(folder,'final')
                current=folder;stem='final';verify_joint(model,ref,current)
            if sha(dll)!=dll_hash:raise RuntimeError('Private deployment not restored')
            phase+=1
            if a.smoke:break
        model.save(out/'final.zip');ref.save(out,'final');restored=verify_joint(model,ref,out)
        if a.smoke:
            report['status']='PASS_POSITION_COMBINED_SMOKE'
        else:
            if len(report['training_games'])!=100:raise RuntimeError('Incomplete authorized game budget')
            report['status']='EVALUATING_FIVE_AFTER';atomic_json(out/'report.json',report)
            report['after']=evaluator(restored,cfg,out,'after',scripts,report)
            if no_history:
                control_curve={'0':dict(actual_training_games=0,transitions=0,ppo_updates=0,evaluation=report['before']),
                    '100':dict(actual_training_games=100,transitions=model.num_timesteps,ppo_updates=model._n_updates,evaluation=report['after'])}
                for milestone in report['milestones']:
                    n=milestone['milestone'];node=algorithm.load(milestone['checkpoint'],device='cpu')
                    evaluation=evaluator(node,cfg,out,f'eval-{n}',scripts,report)
                    control_curve[str(n)]=dict(actual_training_games=milestone['actual_completed_games'],
                        transitions=node.num_timesteps,ppo_updates=node._n_updates,evaluation=evaluation)
                    report.update(control_trajectory=control_curve);atomic_json(out/'report.json',report)
                report.update(control_trajectory=control_curve,history_trajectory=history_trajectory['trajectory'])
                report['status']='PASS_NO_POSITION_MATCHED100'
            else:report['status']='PASS_POSITION_COMBINED100'
        if sha(dll)!=dll_hash or sha(checkpoint)!=bc_hash or not all(sha(p)==HASH for p in PROTECTED):raise RuntimeError('Protected model/deployment changed')
        if not all(sha(ROOT/f)==h for f,h in frozen['files'].items()):raise RuntimeError('Fixed run source changed')
        report.update(finished=time.time(),checkpoint_optimizer_reference_restore=True,private_dll_restored=True,
            final_sha256=sha(out/'final.zip'),source_pins_unchanged=True,reference_updates=ref.bc.updates,
            ppo_updates=model._n_updates,transitions=model.num_timesteps)
    except BaseException as error:
        report.update(status='FAIL',error=repr(error),traceback=traceback.format_exc(),finished=time.time());raise
    finally:
        if dll is not None:report['private_dll_restored']=sha(dll)==dll_hash
        atomic_json(out/'report.json',report)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=2026110301);p.add_argument('--smoke',action='store_true')
    p.add_argument('--without-position-history',action='store_true',help='Matched1481 control; remove only new past-position MLP')
    p.add_argument('--history-trajectory-report',type=Path,help='Completed matching1506 0/25/50/75/100 evaluation report')
    p.add_argument('--teacher-churn-coef',type=float,default=0.,
        help='One-sided off-rollout teacher-set preservation in PPO Adam; default disabled')
    p.add_argument('--teacher-churn-log-margin',type=float,default=0.,
        help='Tolerated drop in log teacher-set probability mass')
    run(p.parse_args())
