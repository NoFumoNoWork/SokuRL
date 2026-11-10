"""Action63 student-only PPO followed by one fresh-label DAgger BC epoch."""
import argparse
import copy
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from omegaconf import OmegaConf
from stable_baselines3.common.logger import configure
from train_takeover import game_view
from train_cross_teaching import StudentEpisodeCallback
from game_runtime.identity import fingerprints
from soku_rl.policy.action63 import contract
from soku_rl.policy.god.package import ScriptPackage
from soku_rl.rl.action63 import Action63Policy,Action63View
from soku_rl.rl.action63_teacher import Action63DAgger
from soku_rl.rl.action63_resume import validate_bundle,publish_checkpoint,atomic_json
from soku_rl.rl.command_supervision import StudentTeacherPPO
from soku_rl.rl.cross_teaching import OriginalGodPolicy,TeacherInputAdapter
from soku_rl.rl.danger_tokens import DangerTokenFeatures
from soku_rl.rl.frame_decisions import DurationRolloutBuffer
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.source_training import actor_hash,critic_state,tree_equal
from soku_rl.rl.takeover_training import ActorBC,save_bundle,restore_bundle
from soku_rl.rl.ppo_audit import PurePPOAudit
from soku_rl.rl.state_residual import StateResidualAction63Policy,CONTRACT as RESIDUAL_CONTRACT
from soku_rl.rl.state_residual import NormalizedStateResidualAction63Policy,NORMALIZED_CONTRACT
from soku_rl.rl.attack_entry_reward import AttackEntryRewardConfig

ROOT=Path(__file__).resolve().parents[2]


def validate_budget(max_cycles,student_games):
    if not 1<=max_cycles<=3000 or (student_games is not None and not 1<=student_games<=1000):
        raise ValueError('Finite cap1..3000 and game quota1..1000 required')


def route_private_game(cfg,game):
    from runtime_storage import STORAGE_ROOT
    game=game.resolve()
    if not game.is_relative_to(STORAGE_ROOT.resolve()) or not (game/'th123.exe').is_file():
        raise ValueError('Existing P-storage private game required')
    if Path(os.environ.get('SOKURL_GAME_DIR','')).resolve()!=game:
        raise ValueError('Parent and worker game routes must agree')
    cfg['runtime']['game_directory']=str(game)


class AuditCallback(StudentEpisodeCallback):
    def _on_rollout_start(self):
        self.start_hash=parameter_hash(self.model.policy);self.proposals=[]

    def _on_step(self):
        actions=np.asarray(self.locals['actions']).reshape(-1)
        for lane,info in enumerate(self.locals['infos']):
            if info.get('actor_source')!='student' or info.get('decision_action')!=int(actions[lane]):
                raise RuntimeError('Teacher executed a PPO action or proposal mismatch')
        feedback=[]
        for lane,info in enumerate(self.locals['infos']):
            for frame_info in info.get('decision_frame_infos',()):
                for row in frame_info.get('command_feedback_updates',()):
                    feedback.append(dict(lane=lane,feedback=row))
        if feedback:
            with (self.out/'command-feedback.jsonl').open('a',encoding='utf-8') as stream:
                for row in feedback:stream.write(json.dumps(row)+'\n')
        self.proposals.append(actions.copy())
        return super()._on_step()

    def _on_rollout_end(self):
        if (parameter_hash(self.model.policy)!=self.start_hash or not self.model.rollout_buffer.full
                or not np.array_equal(self.model.rollout_buffer.actions[:,:,0],np.stack(self.proposals))):
            raise RuntimeError('On-policy rollout identity failed')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=20261024)
    p.add_argument('--student-games',type=int)
    p.add_argument('--max-cycles',type=int,required=True)
    p.add_argument('--command-feedback',action='store_true',
        help='Diagnostic existing native feedback only; no rejection reward')
    p.add_argument('--attack-entry-reward',action='store_true',
        help='Charge25HP per attack choice, reward100HP per new native attack animation')
    p.add_argument('--resume-bundle',type=Path)
    p.add_argument('--initial-policy',type=Path)
    p.add_argument('--stop-file',type=Path)
    p.add_argument('--attack-bc-weight',type=float,default=10.)
    p.add_argument('--reaction-bc-weight',type=float,default=10.)
    p.add_argument('--disable-teacher',action='store_true')
    residual_flags=p.add_mutually_exclusive_group()
    residual_flags.add_argument('--actor-state-residual',action='store_true')
    residual_flags.add_argument('--actor-state-residual-v2',action='store_true')
    p.add_argument('--game-directory',type=Path)
    args=p.parse_args()
    residual_enabled=args.actor_state_residual or args.actor_state_residual_v2
    residual_contract=(NORMALIZED_CONTRACT if args.actor_state_residual_v2 else
        RESIDUAL_CONTRACT if args.actor_state_residual else None)
    policy_class=(NormalizedStateResidualAction63Policy if args.actor_state_residual_v2 else
        StateResidualAction63Policy if args.actor_state_residual else Action63Policy)
    if args.resume_bundle and args.initial_policy:
        raise ValueError('Exact resume and explicit new-phase initialization are mutually exclusive')
    if any(not np.isfinite(v) or not 1<=v<=100 for v in (args.attack_bc_weight,args.reaction_bc_weight)):
        raise ValueError('Teacher BC weights must be finite within1..100')
    guidance_weights=dict(attack_bc_weight=args.attack_bc_weight,reaction_bc_weight=args.reaction_bc_weight)
    bc_coefficient=0. if args.disable_teacher else .1
    validate_budget(args.max_cycles,args.student_games)
    if args.resume_bundle:validate_bundle(args.resume_bundle,ROOT)
    out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs'):raise ValueError('Fresh project-local output required')
    cfg=OmegaConf.to_container(OmegaConf.load(args.config),resolve=True)
    if args.game_directory:
        route_private_game(cfg,args.game_directory)
    if cfg['num_envs']!=2 or cfg['runtime']['fixed_weather']!='clear' or not cfg['runtime']['cards_disabled']:
        raise ValueError('Two balanced Clear/no-card lanes required')
    cfg['algorithm'].pop('initial_policy',None)
    cfg['runtime']['command']=[str(ROOT/'.venv/python.exe'),'-B',str(ROOT/'rl/tools/rollout_worker.py')]
    cfg['runtime']['fresh_reset']=True
    cfg['algorithm']['opponents']=[dict(name='original-god',probability=1.,setup=dict(character=0,palette=0,deck=0),
        policy=dict(kind='rule',name='pressure',rules=cfg['rules']))]
    cfg['episode']['combat_reward'].update(damage_goal_milestone=.2,damage_goal_second_milestone=.3,
        damage_goal_win=.4,damage_goal_bonus_fraction=.5,damage_goal_second_bonus_fraction=.75,
        damage_goal_cumulative=True)
    cfg['output']=str(out);cfg['seed']=args.seed
    entry_reward=(AttackEntryRewardConfig(scale_hp=cfg['episode']['combat_reward'].get('scale',10000.))
                  if args.attack_entry_reward else None)
    entry_contract=None if entry_reward is None else entry_reward.contract()
    cfg['rl']['ppo']['policy_kwargs']=dict(net_arch=[128,128],
        features_extractor_class='soku_rl.rl.danger_tokens.DangerTokenFeatures',
        features_extractor_kwargs=dict(special_slots=0,combat_state=True,current_only=True,
            width=64,heads=4,features_dim=128))
    cfg['algorithm']['ppo']=copy.deepcopy(cfg['rl']['ppo'])
    cfg['action63']=dict(contract=contract(),student_games=args.student_games,max_cycles=args.max_cycles,
        command_feedback_diagnostic=args.command_feedback,
        attack_entry_reward=entry_contract,
        actor_state_residual=residual_contract,
        decision_frames=4,observation_width=1481,initialization='RESUME_COMPLETED_PHASE' if args.resume_bundle else
            'NEW_REWARD_PHASE_EXISTING_STUDENT' if args.initial_policy and entry_reward else
            'NEW_WEIGHTING_PHASE_EXISTING_STUDENT' if args.initial_policy else 'FRESH_RANDOM',
        opponent='original 00_reimu_main.ai full Lua host, not historical DLL parity',
        dagger=dict(enabled=not args.disable_teacher,bc_coefficient=bc_coefficient,
            bc_learning_rate=.001,max_updates_per_rollout=0 if args.disable_teacher else None,
            bc_schedule='disabled' if args.disable_teacher else 'fresh_once',
            epochs=0 if args.disable_teacher else 1,fresh_label_coverage='each valid label exactly once',
            guidance_weights=guidance_weights,weight_normalization='batch_size',overlap='max',
            bc_gradient_clip_scaling='mean_sample_weight_PPO_unchanged',
            batch_size=32,max_cumulative_kl=.005,query_schedule='student_boundary',
            fresh_query_recovery=True,actor_source='student'))
    spec=cfg['rl']['kickstarting']['teacher']
    package=ScriptPackage(ROOT/spec['package'],ROOT/spec['api_source'])
    torch.set_num_threads(int(cfg['rl']['cpu_threads']))
    out.mkdir(parents=True)
    OmegaConf.save(OmegaConf.create(cfg),out/'effective.yaml')
    report=dict(status='RUNNING',initialization='FRESH_RANDOM_NO_CHECKPOINT_LOADED',seed=args.seed,
        source=fingerprints(),contract=contract(),cycles=[],student_game_target=args.student_games,
        max_cycles=args.max_cycles,teacher=package.fingerprint,teacher_controls_student=False,
        teacher_guidance_enabled=not args.disable_teacher,
        teacher_bc_weighting=None if args.disable_teacher else guidance_weights,
        bc_schedule='disabled' if args.disable_teacher else 'fresh_once',
        command_feedback_diagnostic=args.command_feedback,
        native_rejection_penalty_enabled=False,
        attack_entry_reward=entry_contract,
        actor_state_residual_enabled=residual_enabled,
        actor_state_residual_schema=None if residual_contract is None else residual_contract['schema'],
        runtime_game_directory=cfg['runtime']['game_directory'],
        note='Forced protected-input continuations have one-hot distribution/zero Actor gradient, not autonomous choices.')
    report['source_sha256']={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (Path(__file__).resolve(),ROOT/'rl/src/soku_rl/policy/action63.py',
            ROOT/'rl/src/soku_rl/rl/action63.py',ROOT/'rl/src/soku_rl/rl/action63_teacher.py',
            ROOT/'rl/src/soku_rl/rl/command_feedback.py',
            ROOT/'rl/src/soku_rl/rl/attack_entry_reward.py',
            ROOT/'rl/src/soku_rl/env/reward.py',ROOT/'platform/build/bridge/Release/SokuRLBridge.dll')}
    report['effective_config_sha256']=hashlib.sha256((out/'effective.yaml').read_bytes()).hexdigest()
    if args.resume_bundle:
        report.update(initialization='RESUME_VERIFIED_COMPLETED_PHASE',resume_bundle=str(args.resume_bundle.resolve()))
    if args.initial_policy:
        report.update(initialization='NEW_REWARD_PHASE_EXISTING_STUDENT' if entry_reward else 'NEW_WEIGHTING_PHASE_EXISTING_STUDENT',
            initial_policy=str(args.initial_policy.resolve()),
            initial_policy_sha256=hashlib.sha256(args.initial_policy.read_bytes()).hexdigest(),
            phase_reset='New BC optimizer/replay, Lua states, episode counts; preserve student weights/PPO optimizer.')
    start=time.perf_counter();guide=None
    try:
        with game_view(cfg,out,'student',args.seed,num_envs=2) as (raw,interface,backend):
            report['worker_game_directory']=backend.identity['game_directory']
            if args.game_directory and Path(backend.identity['game_directory']).resolve()!=args.game_directory.resolve():
                raise RuntimeError('BLOCKED: worker did not select private game directory')
            raw.player='balanced';raw.opponents=[OriginalGodPolicy(package,'00_reimu_main.ai')]
            raw.env=TeacherInputAdapter(raw.env)
            guide=PurePPOAudit() if args.disable_teacher else Action63DAgger(package,spec,interface,seed=args.seed,out=out,batch_size=32,
                bc_schedule='fresh_once',max_kl=.005,query_schedule='student_boundary',attack_requests=True,
                fresh_query_recovery=True,**guidance_weights)
            view=Action63View(raw,interface,package,supervisor=None if args.disable_teacher else guide,
                audit_feedback=args.command_feedback,attack_entry_reward=entry_reward)
            settings=cfg['rl']['ppo']
            model=StudentTeacherPPO(policy_class,view,device='cpu',seed=args.seed,
                learning_rate=settings['learning_rate'],n_steps=settings['n_steps'],batch_size=settings['batch_size'],
                n_epochs=settings['n_epochs'],gamma=settings['gamma'],gae_lambda=settings['gae_lambda'],
                clip_range=settings['clip_range'],ent_coef=settings['ent_coef'],verbose=0,
                rollout_buffer_class=DurationRolloutBuffer,
                policy_kwargs=dict(net_arch=[128,128],features_extractor_class=DangerTokenFeatures,
                    features_extractor_kwargs=dict(special_slots=0,combat_state=True,current_only=True,
                        width=64,heads=4,features_dim=128)))
            identity=json.loads(json.dumps(dict(actions=contract(),observation=view.observation_contract(),
                teacher=package.fingerprint,reward=cfg['episode']['combat_reward'],ppo=cfg['rl']['ppo'],
                seed=args.seed,teacher_bc_weighting=None if args.disable_teacher else guide.bc_weighting,
                teacher_guidance_enabled=not args.disable_teacher,
                actor_state_residual=residual_contract,
                attack_entry_reward=entry_contract,
                implementation=report['source']['implementation'],game_id=report['source']['game_id'])))
            loader=lambda path,env,device:StudentTeacherPPO.load(path,env=env,device=device,force_reset=True,
                rollout_buffer_class=DurationRolloutBuffer)
            callback=AuditCallback(out,limit=args.student_games);start_cycle=0
            frame_offset=np.zeros(2,dtype=np.int64)
            if args.resume_bundle:
                model,bc,saved=restore_bundle(args.resume_bundle,view,'cpu',identity,bc_coefficient,.001,model_loader=loader)
                guide.restore_state(saved['online_supervision'])
                callback.episodes=copy.deepcopy(saved['student_episodes'])
                start_cycle=saved['next_cycle'];frame_offset=np.asarray(saved['native_frames'],dtype=np.int64)
                raw.rng.bit_generator.state=saved['environment_sampler_rng']
                raw._reset_seeds()
                report['campaign_initial_parameter_hash']=saved['campaign_initial_parameter_hash']
                if guide.completed_rollouts!=start_cycle:raise RuntimeError('Resume cycle counters mismatch')
                if args.student_games is not None and len(callback.episodes)>=args.student_games:
                    raise ValueError('Requested game quota already completed in this bundle')
                if start_cycle>=args.max_cycles:raise ValueError('Resume exceeds finite global cycle cap')
            else:
                if args.initial_policy:
                    model=loader(args.initial_policy,view,'cpu')
                    if type(model.policy) is not policy_class:raise ValueError('Matching Action63 policy architecture required')
                    for name in ('learning_rate','n_steps','batch_size','n_epochs','gamma','gae_lambda','ent_coef'):
                        if getattr(model,name)!=settings[name]:
                            raise ValueError(f'Initial student PPO contract mismatch: {name}')
                bc=ActorBC(model,bc_coefficient,.001)
                report['campaign_initial_parameter_hash']=parameter_hash(model.policy)
            model.set_logger(configure(str(out/'scalars'),['csv']))
            model.command_supervision=guide,bc
            model.save(out/('resumed-entry' if args.resume_bundle else 'initial'))
            report['entry_parameter_hash']=parameter_hash(model.policy)
            report['entry_student_transitions']=model.num_timesteps
            if not args.resume_bundle:
                initial=save_bundle(out/'checkpoint-initial',model,bc,
                    dict(next_cycle=0,online_supervision=guide.save_state(),student_episodes=[],native_frames=[0,0],
                        campaign_initial_parameter_hash=report['campaign_initial_parameter_hash'],
                        environment_sampler_rng=raw.rng.bit_generator.state),identity)
                publish_checkpoint(out/'resume.json',initial,ROOT,next_cycle=0,episodes=0)
            for cycle in range(start_cycle,args.max_cycles):
                before=parameter_hash(model.policy);actor=actor_hash(model.policy);critic=critic_state(model.policy)
                guide.cycle_start_actor=actor;guide.cycle_start_critic=critic
                branch_before=copy.deepcopy(model.policy.state_branch.state_dict()) if residual_enabled else None
                frames=view.native_frames.copy();updates=bc.updates;t=time.perf_counter()
                model.learn(model.n_steps*2,callback=callback,reset_num_timesteps=False)
                if guide.completed_rollouts==cycle+1:
                    if residual_enabled:
                        guide.updates[-1]['state_branch_changed']=not tree_equal(branch_before,model.policy.state_branch.state_dict())
                        if cycle==0 and not guide.updates[-1]['state_branch_changed']:
                            raise RuntimeError('BLOCKED: residual branch received no first-cycle update')
                        if cycle==0 and not args.disable_teacher and not guide.updates[-1].get('bc_state_branch_changed'):
                            raise RuntimeError('BLOCKED: teacher BC did not update residual branch')
                    if cycle==0 and (not guide.updates[-1]['ppo_actor_changed']
                            or not guide.updates[-1]['ppo_critic_changed']
                            or (not args.disable_teacher and
                                (not guide.updates[-1]['bc_actor_changed'] or bc.updates==updates))):
                        raise RuntimeError('BLOCKED: first joint cycle did not prove PPO/BC parameter updates')
                    report['cycles'].append(dict(cycle=cycle,seconds=time.perf_counter()-t,
                        native_frames=(view.native_frames-frames).tolist(),seats=list(raw.players.values()),
                        update=guide.updates[-1],ppo_metrics={k:float(v) for k,v in model.logger.name_to_value.items()
                            if k.startswith('train/') and isinstance(v,(int,float,np.number))}))
                elif args.student_games is not None and len(callback.episodes)>=args.student_games:
                    if parameter_hash(model.policy)!=before:raise RuntimeError('Partial rollout modified policy')
                    report['discarded_quota_tail']=dict(steps=model.rollout_buffer.pos,labels=len(guide.samples))
                    guide.samples.clear();model.rollout_buffer.reset()
                else:raise RuntimeError('Incomplete unexpected rollout')
                report.update(student_games_completed=len(callback.episodes),student_transitions=model.num_timesteps,
                    phase_student_transitions=model.num_timesteps-report['entry_student_transitions'],
                    native_frames=(frame_offset+view.native_frames).tolist(),ppo_epochs=model._n_updates,bc_updates=bc.updates)
                quota=args.student_games is not None and len(callback.episodes)>=args.student_games
                requested_stop=args.stop_file is not None and args.stop_file.exists()
                if cycle%5==0 or quota or requested_stop or cycle+1==args.max_cycles:
                    manifest=save_bundle(out/f'checkpoint-{cycle:04d}',model,bc,
                        dict(next_cycle=guide.completed_rollouts,online_supervision=guide.save_state(),
                            student_episodes=callback.episodes,native_frames=report['native_frames'],
                            environment_sampler_rng=raw.rng.bit_generator.state,
                            campaign_initial_parameter_hash=report['campaign_initial_parameter_hash']),identity)
                    report['latest_bundle']=str(manifest)
                    publish_checkpoint(out/'resume.json',manifest,ROOT,next_cycle=guide.completed_rollouts,episodes=len(callback.episodes))
                atomic_json(out/'progress.json',report)
                if quota or requested_stop:break
            if args.student_games is not None and len(callback.episodes)<args.student_games and not requested_stop:
                raise RuntimeError('BLOCKED: finite cycle cap reached before game quota')
            loader=lambda path,env,device:StudentTeacherPPO.load(path,env=env,device=device,force_reset=True,
                rollout_buffer_class=DurationRolloutBuffer)
            restored,rb,state=restore_bundle(manifest,view,'cpu',identity,bc_coefficient,.001,model_loader=loader)
            if (parameter_hash(restored.policy)!=parameter_hash(model.policy) or rb.updates!=bc.updates
                    or not tree_equal(restored.policy.optimizer.state_dict(),model.policy.optimizer.state_dict())
                    or not tree_equal(rb.optimizer.state_dict(),bc.optimizer.state_dict())):
                raise RuntimeError('Checkpoint/optimizer restore mismatch')
            replacement=PurePPOAudit() if args.disable_teacher else Action63DAgger(package,spec,interface,seed=args.seed,batch_size=32,
                bc_schedule='fresh_once',max_kl=.005,query_schedule='student_boundary',attack_requests=True,
                fresh_query_recovery=True,**guidance_weights)
            replacement.restore_state(state['online_supervision'])
            if not args.disable_teacher and (replacement.actors or replacement.samples or len(replacement.replay)!=len(guide.replay)
                    or not tree_equal(replacement.rng.bit_generator.state,guide.rng.bit_generator.state)):
                raise RuntimeError('Supervisor phase-boundary restore mismatch')
            if args.disable_teacher:
                if view.supervisor is not None or view.frame_observer is not None or rb.updates:
                    raise RuntimeError('Pure PPO unexpectedly attached learner teacher or BC updates')
            else:view.supervisor=replacement
            restored.command_supervision=replacement,rb
            observation=view.reset();actions,_=restored.predict(observation,deterministic=False)
            view.step(actions)
            if (parameter_hash(restored.policy)!=parameter_hash(model.policy)
                    or (not args.disable_teacher and len(replacement.actors)!=2)):
                raise RuntimeError('Restored native reset/control changed policy or lost teachers')
            report.update(status='STOPPED_BY_REQUEST' if requested_stop else 'PASS_GAME_QUOTA' if args.student_games else
                    'PASS_BOUNDED_PURE_PPO_SMOKE' if args.disable_teacher else 'PASS_BOUNDED_JOINT_SMOKE',
                restore=dict(actor=True,ppo_optimizer=True,bc_optimizer=True,supervisor=True,
                    fresh_native_reset=True,stale_lua_restored=False),
                final_parameter_hash=parameter_hash(model.policy),episodes=callback.episodes)
    except BaseException as error:
        report.update(status='BLOCKED' if str(error).startswith('BLOCKED:') else 'FAIL',error=repr(error));raise
    finally:
        report['seconds']=time.perf_counter()-start
        if guide is not None:report['teacher_report']=guide.report()
        (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':main()
