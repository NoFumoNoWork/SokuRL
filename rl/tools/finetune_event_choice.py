"""Strict BC-policy initialization, full-game student-only PPO and paired evaluation."""
import argparse
from collections import Counter
from contextlib import contextmanager
import json
import os
import shutil
from pathlib import Path
import time

import numpy as np
from omegaconf import OmegaConf
import torch
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.logger import configure

from event_bc import private_game, package
from train_takeover import game_view
from train_action63 import AuditCallback
from soku_rl.rl.action63 import Action63View
from soku_rl.rl.cross_teaching import OriginalGodPolicy, TeacherInputAdapter
from soku_rl.rl.frame_decisions import NativeDurationCallback
from soku_rl.rl.combat_branch_bc import ActualRecurrentHistory
from soku_rl.rl.policy_context_log import PolicyContextLog
from soku_rl.rl.pure_ppo_resume import resume_completed_pure
from soku_rl.rl.recurrent_action63 import (
    Action63RecurrentPPO, RecurrentAction63Policy, recurrent_policy_kwargs, CONTRACT)
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.settlement_labels import sha256
from soku_rl.rl.source_stream import atomic_json
from game_runtime.identity import fingerprints

ROOT = Path(__file__).resolve().parents[2]


def validate_pilot_budget(games, rollouts, *, continuation=False):
    if not 1 <= games <= (199 if continuation else 50) or not 1 <= rollouts <= 256:
        raise ValueError('Bounded full-game pilot requires1..50 games and1..256 rollouts')


def initialize_ppo(source, env, settings, seed):
    """Copy every policy tensor strictly, never the BC/PPO optimizer or rollout."""
    if (type(source) is not Action63RecurrentPPO or type(source.policy) is not RecurrentAction63Policy
            or source.observation_space.shape != (1481,) or source.action_space.n != 63):
        raise ValueError('Exact recurrent1481/63 BC policy required')
    target = Action63RecurrentPPO(RecurrentAction63Policy, env, device='cpu', seed=seed,
        policy_kwargs=recurrent_policy_kwargs(), **settings)
    target.policy.load_state_dict(source.policy.state_dict(), strict=True)
    if parameter_hash(target.policy) != parameter_hash(source.policy):
        raise RuntimeError('BC policy transfer changed weights')
    if target.policy.optimizer.state or target.num_timesteps or target._n_updates:
        raise RuntimeError('Fresh PPO optimizer and counters required')
    return target


@contextmanager
def native_view(cfg, out, role, seed, lanes, scripts,*,student_receipts=None):
    with game_view(cfg, out, role, seed, num_envs=lanes) as (raw, interface, backend):
        if Path(backend.identity['game_directory']).resolve()!=Path(cfg['runtime']['game_directory']).resolve():
            raise RuntimeError('Worker is not using the assigned private game')
        raw.player = 'balanced' if lanes == 2 else 0
        raw.opponents = [OriginalGodPolicy(scripts, '01_marisa_main.ai')]
        raw.env = TeacherInputAdapter(raw.env)
        view = Action63View(raw, interface, scripts, supervisor=None, audit_feedback=True)
        if student_receipts is not None:
            from soku_rl.rl.student_input_receipts import attach_student_receipts
            view.student_receipts=attach_student_receipts(view,student_receipts)
        if view.observation_space.shape != (1481,) or view.action_space.n != 63:
            raise RuntimeError('Native view differs from BC contract')
        try:
            yield raw, view, backend
        finally:
            view.close()


def terminal_row(info):
    return dict(frame=int(info['frame']), hp=info['hp'], outcome=info['outcome'],
        learner_seat=int(info['learner_seat']), episode=info['episode'],
        world_seed=info['training_context']['world_seed'],
        opponent_seed=info['training_context']['opponent_seed'],
        metrics=info['combat_metrics'], reward_parts=info.get('combat_reward_summary'),
        source_truncated=bool(info['source_truncated']))


def evaluation_contract(cfg):
    return dict(episode=cfg['episode'],algorithm=cfg['algorithm'],
        fixed_weather=cfg['runtime']['fixed_weather'],cards_disabled=cfg['runtime']['cards_disabled'])


def evaluate(model, cfg, out, phase, seeds, scripts,*,capture_context=False,deterministic=True,sampling_seed=20261101):
    """One lane, explicit resets: no unscored auto-reset games or PPO samples."""
    if type(deterministic) is not bool or type(sampling_seed) is not int or sampling_seed<0:raise ValueError('Explicit evaluation mode and nonnegative sampling seed required')
    before = parameter_hash(model.policy)
    counters = (model.num_timesteps, model._n_updates)
    rows = []
    with native_view(cfg, out, phase, seeds[0], 1, scripts) as (raw, view, _):
        raw.auto_reset = False
        model.policy.set_training_mode(False)
        for seed in seeds:
            for seat in (0, 1):
                action_seed=(sampling_seed ^ int(seed) ^ (seat*0x9E3779B9)) & 0x7FFFFFFF
                if not deterministic:torch.manual_seed(action_seed)
                raw.player = seat
                raw.rng = np.random.default_rng(seed ^ 0x51A7)
                view.seed(seed)
                observations = view.reset()
                memory = None
                starts = np.ones(1, bool)
                choices = Counter()
                started = time.perf_counter()
                writer=None;row=None
                if capture_context:
                    from soku_rl.rl.transition_phase_audit import FrozenContextWriter
                    writer=FrozenContextWriter(out/(phase+'-context')/f'game-{len(rows):03d}',model)
                try:
                    for _ in range(cfg['episode']['max_frames']):
                        old=observations.copy() if writer else None;old_starts=starts.copy()
                        actions, memory = model.predict(observations, state=memory,
                            episode_start=starts, deterministic=deterministic)
                        choices[int(actions[0])] += 1
                        observations, _, dones, infos = view.step(actions)
                        if writer:writer.append(old,actions,old_starts,dones,infos[0])
                        starts = dones
                        if sum(choices.values()) % 128 == 0:
                            atomic_json(out/'live.json',dict(phase=phase,seed=seed,seat=seat,
                                completed_games=len(rows),decisions=sum(choices.values()),
                                frame=int(infos[0]['frame']),seconds=time.perf_counter()-started))
                        if dones[0]:
                            row = dict(terminal_row(infos[0]), seed=seed, seat=seat,
                                decisions=sum(choices.values()), actions=dict(choices),
                                action_sampling_seed=action_seed if not deterministic else None,
                                seconds=time.perf_counter()-started)
                            rows.append(row)
                            atomic_json(out/(phase+'.json'), dict(status='RUNNING', games=rows))
                            break
                    else:raise RuntimeError('Native episode exceeded explicit horizon')
                finally:
                    if writer:writer.close(row)
    if before != parameter_hash(model.policy) or counters != (model.num_timesteps, model._n_updates):
        raise RuntimeError('Evaluation modified weights or PPO counters')
    atomic_json(out/(phase+'.json'), dict(status='PASS_FROZEN_NATIVE_EVALUATION',
        games=rows, parameter_hash=before, deterministic=deterministic,
        sampling_seed=sampling_seed if not deterministic else None, teacher_controls_student=False,
        policy_updates=0, ppo_samples_added=0,evaluation_contract=evaluation_contract(cfg) if 'runtime' in cfg else None))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--environment-config', type=Path, required=True)
    parser.add_argument('--game-template', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--student-games', type=int, default=32)
    parser.add_argument('--training-game-cap',type=int,choices=(200,300),default=200,
        help='Explicit cumulative ceiling;300 only for completed reference continuation')
    parser.add_argument('--max-rollouts', type=int, default=256)
    parser.add_argument('--seed', type=int, default=20261028)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--smoke-full-rollout',action='store_true',help='One smoke rollout with unchanged production PPO settings')
    parser.add_argument('--smoke-cycles',type=int,default=1,help='Bounded correctness check:1..3 rollouts, requires --smoke')
    parser.add_argument('--audit-policy-context', action='store_true')
    parser.add_argument('--audit-student-inputs',action='store_true',help='Opt-in original decision/logprob -> submitted keys -> existing executor feedback receipts; no loss changes')
    parser.add_argument('--resume-ppo-run',type=Path,help='Passed completed matching PPO objective only')
    parser.add_argument('--reference-config',type=Path,help='Explicit bounded recorded-node auxiliary loss; default off')
    parser.add_argument('--freeze-reference-strength',action='store_true',help='After strict completed reference restore freeze its current positive factor; preserve all counters')
    parser.add_argument('--reference-window-all-groups',action='store_true',help='Explicit coverage fork: retain original sample plus other recorded labels in same window')
    parser.add_argument('--allow-reference-window-migration',action='store_true',help='Accept exact archived pre-coverage helper SHAs after strict completed reference restore')
    parser.add_argument('--reference-neighbors',choices=('on','off'),default='on',help='Ablation only; coefficients unchanged')
    parser.add_argument('--fixed-rollouts',type=int,help='Controlled fixed transition budget,1..32 full rollouts')
    parser.add_argument('--pilot-rollouts',type=int,default=0,help='Require completed battles in both lanes at this gate')
    parser.add_argument('--evaluation-pairs',type=int,default=8)
    parser.add_argument('--baseline-evaluation',type=Path)
    parser.add_argument('--phase-audit',action='store_true')
    parser.add_argument('--capture-evaluation-context',action='store_true')
    args = parser.parse_args()
    if args.smoke_full_rollout and not args.smoke:raise ValueError('Full-rollout smoke requires --smoke')
    if not 1<=args.smoke_cycles<=3 or (args.smoke_cycles!=1 and not args.smoke):raise ValueError('Explicit1..3 smoke cycles only')
    if args.fixed_rollouts is not None and (args.smoke or not 1<=args.fixed_rollouts<=32):raise ValueError('Fixed1..32 real rollouts only')
    if not 1<=args.evaluation_pairs<=8:raise ValueError('Explicit1..8 paired worlds required')
    if args.pilot_rollouts and (args.fixed_rollouts is None or not 1<=args.pilot_rollouts<=args.fixed_rollouts):raise ValueError('Pilot gate requires a fixed budget')
    if args.freeze_reference_strength and (args.reference_config is None or args.resume_ppo_run is None):raise ValueError('Freeze requires explicit completed reference parent')
    if (args.reference_window_all_groups or args.allow_reference_window_migration) and (args.reference_config is None or args.resume_ppo_run is None):raise ValueError('Window coverage requires completed reference parent')
    if args.reference_neighbors=='off' and args.reference_config is None:raise ValueError('Neighbor ablation requires reference mode')
    if args.baseline_evaluation and args.resume_ppo_run:raise ValueError('Select one exact baseline source')
    if args.training_game_cap==300 and (args.resume_ppo_run is None or args.reference_config is None):
        raise ValueError('Cap300 requires completed reference continuation')
    out = args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs'):
        raise ValueError('Fresh project-local run required')
    validate_pilot_budget(args.student_games,args.max_rollouts,continuation=args.resume_ppo_run is not None)
    if args.resume_ppo_run is not None:
        args.resume_ppo_run=args.resume_ppo_run.resolve()
        if not args.resume_ppo_run.is_relative_to(ROOT/'rl/runs'):raise ValueError('Project-local resume required')
    for path in (args.checkpoint, args.environment_config, args.game_template):
        if not path.resolve().is_relative_to(ROOT):
            raise ValueError('Project-local sources only')
    reference_cfg=None
    if args.reference_config:
        from soku_rl.rl.ppo_reference import ReferenceConfig
        args.reference_config=args.reference_config.resolve()
        if not args.reference_config.is_relative_to(ROOT):raise ValueError('Project-local reference config required')
        values=OmegaConf.to_container(OmegaConf.load(args.reference_config),resolve=True)
        values['bank']=str((ROOT/values['bank']).resolve())
        if not Path(values['bank']).is_relative_to(ROOT/'rl/runs'):raise ValueError('Project-local reference bank required')
        reference_cfg=ReferenceConfig(**values)
    if args.baseline_evaluation:
        args.baseline_evaluation=args.baseline_evaluation.resolve()
        if not args.baseline_evaluation.is_relative_to(ROOT/'rl/runs'):raise ValueError('Project-local baseline required')
    import psutil
    if any((p.info['name'] or '').lower() == 'th123.exe' for p in psutil.process_iter(['name'])):
        raise RuntimeError('Resolve existing game ownership before private deployment')
    out.mkdir(parents=True)
    for key, sub in [('TEMP','tmp'),('TMP','tmp'),('MPLCONFIGDIR','mpl'),
                     ('TORCH_HOME','torch'),('CUDA_CACHE_PATH','cuda-cache')]:
        folder=out/sub; folder.mkdir(exist_ok=True); os.environ[key]=str(folder)
    torch.set_num_threads(1)
    # Shared freeze helper already records the dependencies used by this driver.
    from train_hit_guard import freeze
    from train_event_choice import check_sources
    source_identity=freeze(out)
    dependencies=['rl/src/soku_rl/rl/pure_ppo_resume.py']
    if args.audit_student_inputs:dependencies+=['rl/src/soku_rl/rl/student_input_receipts.py']
    if reference_cfg:dependencies+=['rl/src/soku_rl/rl/ppo_reference.py',str(args.reference_config.relative_to(ROOT)).replace('\\','/')]
    if args.phase_audit or args.capture_evaluation_context:dependencies+=['rl/src/soku_rl/rl/transition_phase_audit.py']
    for dependency in dependencies:
        source_identity['files'][dependency]=sha256(ROOT/dependency)
        saved=out/'code'/dependency;saved.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/dependency,saved)
    atomic_json(out/'identity.json',source_identity)
    cfg = OmegaConf.to_container(OmegaConf.load(args.environment_config), resolve=True)
    cfg['num_envs']=2; cfg['output']=str(out); cfg['seed']=args.seed
    cfg['episode']['max_frames']=7200
    cfg['runtime']['game_directory']=str(out/'game')
    cfg['runtime']['command']=[str(ROOT/'.venv/python.exe'),'-B',str(ROOT/'rl/tools/rollout_worker.py')]
    cfg['runtime']['fresh_reset']=True
    if cfg['runtime']['fixed_weather'] != 'clear' or not cfg['runtime']['cards_disabled']:
        raise ValueError('Clear/no-card deployment required')
    if (cfg['episode']['decision_frames'] != 1 or cfg['episode']['latency_frames'] != 0
            or cfg['algorithm']['matchups']['learner']['character'] != 1
            or cfg['algorithm']['opponents'][0]['setup']['character'] != 1):
        raise ValueError('Mirror Marisa and underlying1F/latency0 contract required')
    if any(cfg['episode']['combat_reward'].get(k) is not None for k in
           ('damage_goal_win','damage_goal_milestone','damage_goal_second_milestone')):
        raise ValueError('Full-game source configuration must not contain damage-goal termination')
    settings = OmegaConf.to_container(OmegaConf.load(ROOT/'rl/config/action63_lstm256.yaml'), resolve=True)['ppo']
    if args.smoke and not args.smoke_full_rollout and args.resume_ppo_run is None:
        settings.update(n_steps=16, batch_size=16, n_epochs=1)
    OmegaConf.save(OmegaConf.create(cfg), out/'environment.yaml')
    scripts = package(args.environment_config)
    report = dict(status='PREPARING', contract=CONTRACT, settings=settings,
        source=fingerprints(), checkpoint=str(args.checkpoint.resolve()),
        checkpoint_sha256=sha256(args.checkpoint), student_games_target=None if args.fixed_rollouts else args.student_games,
        fixed_rollouts=args.fixed_rollouts,pilot_rollouts=args.pilot_rollouts,training_game_cap=args.training_game_cap,
        teacher_bc=reference_cfg is not None, teacher_controls_student=False, cycles=[], training_games=[],
        evaluation_seeds=[2026102801+i*1009 for i in range(args.evaluation_pairs)],
        policy_initialization='STRICT_BC_ALL_POLICY_WEIGHTS_FRESH_PPO_ADAM',
        input_interruption_mode='reaction_transition_v2',
        recurrent_history='Recomputed from actual current-episode observations after each PPO update',
        audit_policy_context=args.audit_policy_context,
        critic_note='Critic-exclusive weights were not fitted by BC; shared encoder changed.',
        smoke=args.smoke, pid=os.getpid())
    atomic_json(out/'report.json', report)
    private_game(args.game_template, out/'game')
    dll=out/'game/modules/SokuRLBridge/SokuRLBridge.dll'; original=sha256(dll)
    os.environ.update(SOKURL_GAME_DIR=str(out/'game'), SOKURL_ANIMATION_PLAYERS_ONLY='1',
        SOKURL_COMPACT_OBSERVATION='0', SOKURL_COMBAT_PROVENANCE_V10='1')
    os.environ.pop('SOKURL_FAST_RESET_PROVIDER', None)
    os.environ.pop('SOKURL_ISOLATED_GAME_ROOT', None)
    started=time.perf_counter()
    try:
        source=Action63RecurrentPPO.load(args.checkpoint, device='cpu')
        report['initial_parameter_hash']=parameter_hash(source.policy)
        previous=None;completed_before=0
        if args.resume_ppo_run:
            previous=json.loads((args.resume_ppo_run/'report.json').read_text(encoding='utf-8'))
        if not args.smoke:
            if args.baseline_evaluation:
                baseline=json.loads(args.baseline_evaluation.read_text())
                if (baseline['status']!='PASS_FROZEN_NATIVE_EVALUATION' or baseline['parameter_hash']!=parameter_hash(source.policy)
                    or baseline.get('evaluation_contract')!=evaluation_contract(cfg)
                    or [(g['seed'],g['seat']) for g in baseline['games']]!=[(s,j) for s in report['evaluation_seeds'] for j in (0,1)]):
                    raise ValueError('Common baseline identity/config/pairs differ')
                report['before']=baseline['games'];shutil.copyfile(args.baseline_evaluation,out/'before.json')
                report['before_reused_from']=dict(path=str(args.baseline_evaluation),sha256=sha256(args.baseline_evaluation))
            elif previous is not None:
                baseline=json.loads((args.resume_ppo_run/'after.json').read_text(encoding='utf-8'))
                expected='PASS_BOUNDED_REFERENCE_PPO' if reference_cfg else 'PASS_BOUNDED_BC_TO_PPO'
                if (previous['status']!=expected or baseline['status']!='PASS_FROZEN_NATIVE_EVALUATION'
                        or baseline['parameter_hash']!=parameter_hash(source.policy)):
                    raise ValueError('Previous frozen evaluation does not match selected checkpoint')
                report['before']=baseline['games'];shutil.copyfile(args.resume_ppo_run/'after.json',out/'before.json')
                report['before_reused_from']=dict(path=str(args.resume_ppo_run/'after.json'),sha256=sha256(args.resume_ppo_run/'after.json'))
            else:
                report['status']='EVALUATING_BC_BEFORE_PPO'; atomic_json(out/'report.json',report)
                report['before']=evaluate(source,cfg,out,'before',report['evaluation_seeds'],scripts,capture_context=args.capture_evaluation_context)
        if sha256(dll)!=original: raise RuntimeError('Private DLL not restored after evaluation')
        with native_view(cfg,out,'ppo',args.seed,2,scripts,student_receipts=out/'student-inputs' if args.audit_student_inputs else None) as (_,view,backend):
            reference=None
            if reference_cfg:
                from soku_rl.rl.ppo_reference import BoundedReference
                from train_hit_guard import Data,DATASET,FEATURES
                reference_data=Data()
                reference_data.reference_identity=dict(dataset_sha256=sha256(DATASET),features_sha256=sha256(FEATURES/'report.json'))
                # Construct the reference on the strictly restored model below.
            if args.resume_ppo_run:
                protected=ROOT/'rl/runs/protected-checkpoints/cp_bc_hitguard_20261029_a5396922/model.zip'
                reference=sha256(protected)
                if reference!='a5396922bac9b19e9ecd6111ae8d016b0573e035875c03029df74c22d4b0abd0':raise ValueError('Protected BC changed')
                protected_hash=reference
                reference_identity=None
                if reference_cfg:
                    reference=BoundedReference(source,reference_data,reference_cfg,neighbors_enabled=args.reference_neighbors=='on')
                    inherited_fixed=previous.get('reference_retention',{}).get('fixed_schedule')
                    if inherited_fixed is not None:
                        if args.freeze_reference_strength:raise ValueError('Parent already fixed; inherit explicitly recorded schedule without a new fork')
                        reference.freeze_strength(inherited_fixed['factor'],inherited_fixed['origin_frames'])
                    if previous.get('reference_retention',{}).get('window_supervision') is not None:
                        if args.reference_window_all_groups:raise ValueError('Parent window coverage already set')
                        reference.expand_window_supervision()
                    reference_identity=reference.identity
                model,continuation=resume_completed_pure(args.resume_ppo_run,args.checkpoint,view,protected_hash,settings,args.student_games,
                    reference_identity=reference_identity,training_game_cap=args.training_game_cap,
                    allow_reference_schedule_migration=args.freeze_reference_strength,
                    allow_reference_window_migration=args.allow_reference_window_migration or args.reference_window_all_groups)
                completed_before=continuation['previous_completed_games']
                report.update(continuation=continuation,reference_bc_sha256=protected_hash,
                    policy_initialization='EXACT_COMPLETED_PPO_POLICY_ADAM_COUNTERS_FRESH_MATCHES')
                atomic_json(out/'continuation.json',continuation)
                torch.manual_seed(args.seed);np.random.seed(args.seed)
            else:model=initialize_ppo(source,view,settings,args.seed)
            if reference_cfg:
                reference=BoundedReference(model,reference_data,reference_cfg,
                    reference=reference.reference if reference is not None else None,neighbors_enabled=args.reference_neighbors=='on')
                if args.resume_ppo_run:
                    inherited_fixed=previous.get('reference_retention',{}).get('fixed_schedule')
                    if inherited_fixed is not None:
                        reference.freeze_strength(inherited_fixed['factor'],inherited_fixed['origin_frames'])
                    if previous.get('reference_retention',{}).get('window_supervision') is not None:
                        reference.expand_window_supervision()
                    reference.restore(args.resume_ppo_run)
                if args.freeze_reference_strength:
                    origin=reference.frames_seen;factor=reference.config.factor(origin)
                    reference.freeze_strength(factor,origin)
                    report['reference_schedule_change']=dict(source_identity=reference_identity,
                        fixed_schedule=reference.identity['fixed_schedule'],policy_Adam_counters_unchanged=True)
                if args.reference_window_all_groups:
                    reference.expand_window_supervision()
                    report['reference_coverage_change']=dict(kind='same_window_all_recorded_groups',original_nodes_retained=True,
                        causal_prefix_unchanged=True,coefficients_and_update_cap_unchanged=True)
                report['reference_retention']=reference.identity
                report['reference_bc_sha256']=reference.identity['encoder_sha256']
                report['training_objective']='PPO_WITH_RECORDED_REFERENCE'
            else:reference=None
            reference_origin=reference.frames_seen if reference else 0
            model.set_logger(configure(str(out/'scalars'),['csv']))
            model.save(out/'initial.zip')
            audit=AuditCallback(out,limit=None if args.smoke or args.fixed_rollouts else args.student_games)
            history=ActualRecurrentHistory()
            phase_audit=None
            if args.phase_audit:
                from soku_rl.rl.transition_phase_audit import TransitionPhaseAudit
                phase_audit=TransitionPhaseAudit(out/'phase-models',checkpoints={0,max(0,args.pilot_rollouts-1),(args.fixed_rollouts or 1)-1})
            receipt_callbacks=[]
            if args.audit_student_inputs:
                from soku_rl.rl.student_input_receipts import StudentReceiptCallback
                receipt_callbacks=[StudentReceiptCallback(view.student_receipts)]
            callback=CallbackList([NativeDurationCallback(),history,
                *([PolicyContextLog(out/'policy-context',training_tensors=True)] if args.audit_policy_context else []),
                *([phase_audit] if phase_audit else []),
                *receipt_callbacks,audit])
            report['runtime_identity']=backend.identity
            for cycle in range(args.smoke_cycles if args.smoke else args.fixed_rollouts or args.max_rollouts):
                before=parameter_hash(model.policy); updates=model._n_updates
                report.update(status='TRAINING',cycle=cycle)
                atomic_json(out/'report.json',report)
                t=time.perf_counter()
                reference_preparation=reference.prepare_cycle(reference_origin+int(view.native_frames.sum())) if reference else None
                if phase_audit:phase_audit.begin(model,cycle,history)
                learn_started=time.perf_counter()
                model.learn(model.n_steps*2,callback=callback,reset_num_timesteps=False)
                learn_seconds=time.perf_counter()-learn_started
                complete=model.rollout_buffer.full
                if not complete:
                    if parameter_hash(model.policy)!=before or model._n_updates!=updates:
                        raise RuntimeError('Partial quota tail unexpectedly updated weights')
                    if len(audit.episodes)<args.student_games:
                        raise RuntimeError('Unexplained partial PPO rollout')
                elif parameter_hash(model.policy)==before:
                    raise RuntimeError('Complete PPO rollout did not update policy')
                if complete and phase_audit:phase_audit.after_ppo(model)
                reference_update=None
                if complete and reference:
                    reference_update=reference.update(reference_origin+int(view.native_frames.sum()))
                elif reference:
                    reference.advance(reference_origin+int(view.native_frames.sum()))
                    reference_update=reference.cancel_pending('PARTIAL_QUOTA_TAIL_NO_REFERENCE_UPDATE')
                h=time.perf_counter()
                if complete:history.refresh(model)
                if complete and phase_audit:phase_audit.after_reference(model,history)
                history_seconds=time.perf_counter()-h
                model.save(out/'latest.zip')
                if reference:reference.save(out,'latest')
                report['cycles'].append(dict(cycle=cycle,full_rollout=complete,
                    seconds=time.perf_counter()-t,ppo_updates=model._n_updates,
                    transitions=model.num_timesteps,native_frames=view.native_frames.tolist(),
                    parameter_hash=parameter_hash(model.policy),learn_seconds=learn_seconds,history_seconds=history_seconds,
                    reference=reference_update,reference_preparation=reference_preparation))
                report['training_games']=audit.episodes
                report['cumulative_training_games']=completed_before+len(audit.episodes)
                if report['cumulative_training_games']>args.training_game_cap:raise RuntimeError('Cumulative training budget exceeded')
                atomic_json(out/'report.json',report)
                if args.pilot_rollouts and cycle+1==args.pilot_rollouts:
                    lanes=Counter(g['lane'] for g in audit.episodes)
                    if any(lanes[j]<1 for j in (0,1)):raise RuntimeError('Pilot did not complete a battle in each lane')
                    model.save(out/'pilot.zip')
                    if reference:reference.save(out,'pilot')
                    report['pilot_gate']=dict(status='PASS_BOTH_LANES_COMPLETE',games=len(audit.episodes),lanes=dict(lanes),parameter_hash=parameter_hash(model.policy))
                    atomic_json(out/'report.json',report)
                if (args.smoke and cycle+1>=args.smoke_cycles) or (args.fixed_rollouts and cycle+1>=args.fixed_rollouts) or (not args.smoke and not args.fixed_rollouts and len(audit.episodes)>=args.student_games):break
            else:
                raise RuntimeError('Rollout safety cap reached before full-game quota')
            model.save(out/'final.zip')
            if reference:reference.save(out,'final')
            restored=Action63RecurrentPPO.load(out/'final.zip',device='cpu')
            if parameter_hash(restored.policy)!=parameter_hash(model.policy):
                raise RuntimeError('Final PPO checkpoint restore mismatch')
            if reference:
                check=BoundedReference(restored,reference_data,reference_cfg,reference=reference.reference,neighbors_enabled=args.reference_neighbors=='on')
                if 'fixed_schedule' in reference.identity:
                    fixed=reference.identity['fixed_schedule'];check.freeze_strength(fixed['factor'],fixed['origin_frames'])
                if 'window_supervision' in reference.identity:check.expand_window_supervision()
                check.restore(out)
                report['reference_checkpoint_restore']=True
                report['reference_progress']=dict(cycles=check.cycles,frames_seen=check.frames_seen,
                    labels_seen=check.labels_seen,updates=check.bc.updates)
            report.update(ppo_updates=model._n_updates,student_transitions=model.num_timesteps,
                native_frames=view.native_frames.tolist(),checkpoint_restore=True,
                cumulative_training_games=completed_before+len(audit.episodes))
        if sha256(dll)!=original: raise RuntimeError('Private DLL not restored after PPO')
        if not args.smoke:
            report['status']='EVALUATING_PPO_AFTER'; atomic_json(out/'report.json',report)
            report['after']=evaluate(restored,cfg,out,'after',report['evaluation_seeds'],scripts,capture_context=args.capture_evaluation_context)
        if sha256(dll)!=original: raise RuntimeError('Private DLL not restored after final evaluation')
        if sha256(args.checkpoint)!=report['checkpoint_sha256']:
            raise RuntimeError('Original BC checkpoint changed')
        check_sources(source_identity)
        status='PASS_BOUNDED_REFERENCE_PPO' if reference_cfg else 'PASS_BOUNDED_BC_TO_PPO'
        report.update(status=('PASS_REFERENCE_NATIVE_SMOKE' if reference_cfg else 'PASS_BC_TO_NATIVE_PPO_SMOKE') if args.smoke else status,
            private_dll_restored=True, original_checkpoint_unchanged=True)
    except BaseException as error:
        report.update(status='FAIL',error=repr(error)); raise
    finally:
        report['seconds']=time.perf_counter()-started
        atomic_json(out/'report.json',report)
    print(json.dumps(dict(status=report['status'],seconds=report['seconds'])),flush=True)


if __name__=='__main__':main()
