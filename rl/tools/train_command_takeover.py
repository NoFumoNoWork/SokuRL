"""Explicit command-contract PPO/BC; complete episodes and phase-boundary resume.

Student rollouts are on-policy. Teacher decisions enter only the bounded BC
buffer. Auxiliary episodes cannot write PPO returns or its rollout buffer.
"""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import pickle
import time

import numpy as np
import torch
from omegaconf import OmegaConf
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure

from train_takeover import game_view, FrameEpisodeRecords
from smoke_command_intents import json_scalar
from soku_rl.env.encoding import encode_action
from soku_rl.env.observation.shared_native import SCHEMA, decode_shared
from soku_rl.policy.god.command_intents import IntentSourceTeacher
from soku_rl.policy.god.native_feedback import NativeTeacherFeedback
from soku_rl.policy.god.package import ScriptPackage
from soku_rl.rl.curriculum import FixedOpponentSchedule
from soku_rl.rl.frame_decisions import NativeDurationCallback
from soku_rl.rl.intent_commands import (CommandDecisionView, command_contract,
    migrate_intent_student, load_command_student, teacher_choice)
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.takeover_training import (ActorBC, Demonstrations, TakeoverSchedule,
    digest, save_bundle, restore_bundle)

ROOT = Path(__file__).resolve().parents[2]


def command_episode(model, cfg, package, out, seed, *, teacher, demos, frame_cap, mask):
    """Fresh auxiliary process, one episode, teacher state never crosses reset."""
    role = 'teacher' if teacher else 'evaluation'
    result = dict(role=role, seed=seed, status='RUNNING', teacher_frames=0,
                  frames=0, decisions=0, valid_choices=0, reasons={})
    before = parameter_hash(model.policy)
    counters = (model.num_timesteps, model._n_updates, model.rollout_buffer.pos, model.rollout_buffer.full)
    started = time.perf_counter()
    try:
        with game_view(cfg, out, role, seed) as (raw, interface, backend):
            raw.auto_reset = False
            view = CommandDecisionView(raw, interface, package)
            obs = view.reset()
            receipts, latest, trace = [], None, None
            actor = None
            if teacher:
                spec = cfg['rl']['kickstarting']['teacher']
                actor = IntentSourceTeacher(package, spec['script'], seed, interface,
                    initial_action=interface.action(encode_action((0,)*8)),
                    instruction_limit=spec['instruction_limit'])
                native = decode_shared(view.current[0], schema=SCHEMA)
                join = NativeTeacherFeedback(interface, 0, raw.reset_infos[0]['segment'],
                                             initial_facing=int(native.players[0]['dir']))
                latest = actor.query(view.current[0], schema=SCHEMA, trusted_boundary=True, legal_actions=mask)
                trace = (out/f'teacher-{seed}.pkl').open('wb')
                def observe(lane, previous, following, done, info):
                    nonlocal latest
                    current = decode_shared(following, schema=SCHEMA)
                    actual = int(view.last_primitive_actions[lane])
                    receipt, boundary, evidence = join.observe(int(current.world['frame']),
                        info['native_combat_events'], actual, actor, current)
                    receipts.append(receipt)
                    pickle.dump(dict(frame=receipt.frame, actual_primitive=actual,
                        receipt=asdict(receipt), evidence=evidence, advice=latest), trace, protocol=5)
                    controller = view.controllers[lane]
                    owns = bool(controller.execution and controller.catalog[controller.active]['kind']
                                in ('source', 'hold', 'source_hold'))
                    latest = actor.query(following, schema=SCHEMA, receipt=receipt,
                        trusted_boundary=bool(boundary), legal_actions=mask, terminal=done,
                        command_boundary=int(current.world['frame']) % 4 == 0, executor_has_plan=owns)
                view.frame_observer = observe
            try:
                while result['frames'] < frame_cap:
                    # A complete 4F decision may be shortened only by a real terminal.
                    if frame_cap-result['frames'] < 4:
                        raise RuntimeError('BLOCKED: budget cannot contain next complete decision')
                    if teacher:
                        choice, valid, reason = teacher_choice(latest, actor, view.controllers[0])
                    else:
                        choice = int(model.predict(obs, deterministic=True)[0][0])
                        valid, reason = False, 'INDEPENDENT_STUDENT'
                    old, start = obs[0].copy(), len(receipts)
                    obs, reward, done, infos = view.step(np.asarray([choice]))
                    info = infos[0]
                    duration = int(info['decision_native_frames'])
                    result['frames'] += duration
                    result['decisions'] += 1
                    result['reasons'][reason] = result['reasons'].get(reason, 0)+1
                    if teacher:
                        consumed = len(receipts)-start == duration and all(r.consumed for r in receipts[start:])
                        trusted = bool(valid and consumed)
                        if view.controllers[0].execution:
                            view.controllers[0].teacher_plan_trusted = trusted
                        demos.add(old, int(choice), actor_source='teacher', valid=trusted,
                            context=dict(seed=seed, decision=result['decisions']-1,
                                frame=result['frames']-duration, native_duration=duration,
                                command=view.catalog[choice]['name'], reason=reason,
                                schema=command_contract()['schema'], episode=info['episode_id']))
                        result['valid_choices'] += int(trusted)
                        result['teacher_frames'] += duration
                    if done[0]:
                        result.update(status='PASS_EPISODE', outcome=('timeout' if info['source_truncated']
                            else 'win' if info['outcome']=='p1_win' else 'draw' if info['outcome']=='double_ko'
                            else 'loss'), terminal_outcome=info['outcome'],
                            reward_summary=info.get('combat_reward_summary'),
                            native_teacher=actor.report() if actor else None)
                        break
                else:
                    raise RuntimeError('BLOCKED: episode did not terminate within native frame cap')
            finally:
                view.frame_observer = None
                if trace:
                    trace.close()
        if parameter_hash(model.policy) != before or counters != (
                model.num_timesteps, model._n_updates, model.rollout_buffer.pos, model.rollout_buffer.full):
            raise RuntimeError('auxiliary phase modified student/PPO state')
        result.update(policy_hash=before, ppo_buffer_frames_added=0)
        return result
    except BaseException as error:
        result.update(status='BLOCKED' if 'BLOCKED:' in str(error) else 'FAIL', error=repr(error))
        raise
    finally:
        result['seconds'] = time.perf_counter()-started
        (out/f'{role}-{seed}.json').write_text(json.dumps(result, indent=2, default=json_scalar), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume', help='trusted local completed-phase manifest, never a live Lua snapshot')
    args = parser.parse_args()
    out = Path(args.output).resolve()
    if not out.is_relative_to(ROOT/'rl/runs'):
        raise ValueError('new project-local rl/runs output required')
    options = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    cfg = OmegaConf.to_container(OmegaConf.load(options['training_config']), resolve=True)
    if (cfg['episode']['decision_frames'] != 1 or cfg['episode']['latency_frames'] != 0
            or options['segment_boundary'] != 'episode' or options['schedule'] != 'independent_recent_win_streak_v2'):
        raise ValueError('existing1F/no-latency environment and explicit episode schedule required')
    for key in ('cycles','num_envs','student_rollout_quota','teacher_bc_updates_per_cycle',
                'bc_batch_size','native_frame_cap','demo_capacity','demo_max_bytes','evaluation_interval'):
        if type(options[key]) is not int or options[key] < 1:
            raise ValueError('positive bounded configuration required: '+key)
    out.mkdir(parents=True, exist_ok=False)
    cfg['runtime']['fresh_reset'] = True
    os.environ['SOKURL_NATIVE_CPU_FRESH_RESET'] = '1'
    os.environ['SOKURL_CPU_RESET_PROCESS_RESTART'] = '0'
    torch.set_num_threads(cfg['rl'].get('cpu_threads', 4))
    spec = cfg['rl']['kickstarting']['teacher']
    package = ScriptPackage(spec['package'], spec['api_source'])
    identity = dict(schema=2, config=options, command=command_contract(),
        teacher=package.original_fingerprint, source_checkpoint=digest(options['student_checkpoint']),
        training_config=digest(options['training_config']), algorithm='student PPO then teacher-only Actor BC')
    sources = ['tools/train_command_takeover.py','tools/train_takeover.py',
        'src/soku_rl/rl/intent_commands.py','src/soku_rl/rl/frame_decisions.py',
        'src/soku_rl/rl/takeover_training.py','src/soku_rl/rl/compact_shared.py',
        'src/soku_rl/policy/god/command_intents.py','src/soku_rl/policy/god/continuous.py',
        'src/soku_rl/policy/god/native_feedback.py']
    identity['implementation'] = {p:digest(ROOT/'rl'/p) for p in sources}
    (out/'config.json').write_text(json.dumps(dict(options=options, training=cfg, identity=identity),indent=2),encoding='utf-8')
    started = time.perf_counter()
    report = dict(status='RUNNING')
    try:
        with game_view(cfg, out, 'student', options['seed'], options['num_envs']) as (raw, interface, backend):
            view = CommandDecisionView(raw, interface, package)
            donor = PPO.load(options['student_checkpoint'], device='cpu')
            mask = tuple(i not in donor.policy.masked_actions for i in range(90))
            if args.resume:
                manifest = Path(args.resume).resolve()
                if not manifest.is_relative_to(ROOT/'rl/runs'):
                    raise ValueError('trusted project-local resume only')
                model, bc, state = restore_bundle(manifest, view, cfg['device'], identity,
                    options['teacher_bc_coef'], options['bc_learning_rate'], model_loader=load_command_student)
            else:
                # Only explicit short-test overrides; normal runs preserve donor PPO settings.
                for name in ('n_steps','batch_size','n_epochs'):
                    if name in options.get('ppo_overrides', {}):
                        setattr(donor, name, int(options['ppo_overrides'][name]))
                donor.seed = options['seed']
                model = migrate_intent_student(donor, view, cfg['device'])
                bc = ActorBC(model, options['teacher_bc_coef'], options['bc_learning_rate'])
                state = dict(cycle=0, phase='ppo', evaluations=[], native_frames=0,
                    rng=np.random.default_rng(options['seed']).bit_generator.state,
                    demos=Demonstrations(options['demo_capacity'], options['demo_max_bytes'],int(view.action_space.n)),
                    phases=[], bundle_serial=0, bc_cycle_updates=0)
            del donor
            model.set_logger(configure(str(out/'scalars'), ['csv']))
            records = FrameEpisodeRecords(out, 32768, FixedOpponentSchedule(),cfg['episode']['combat_reward']['scale'])
            rng = np.random.default_rng()
            rng.bit_generator.state = state['rng']
            if 'student_env_rng' in state:
                raw.rng.bit_generator.state = state['student_env_rng']
            def checkpoint():
                state['rng'] = rng.bit_generator.state
                state['student_env_rng'] = raw.rng.bit_generator.state
                state['bundle_serial'] += 1
                path = save_bundle(out/f"checkpoint-{state['bundle_serial']:04d}",model,bc,state,identity)
                (out/'latest.json').write_text(json.dumps(dict(manifest=str(path),phase=state['phase'],cycle=state['cycle'])),encoding='utf-8')
            checkpoint()
            while state['cycle'] < options['cycles']:
                if state['phase'] == 'ppo':
                    budget = model.n_steps*model.n_envs*options['student_rollout_quota']
                    if state['native_frames']+4*budget > options['native_frame_cap']:
                        raise RuntimeError('BLOCKED: remaining cap cannot contain student rollout')
                    start_frames = view.native_frames.copy()
                    start_steps, start_updates = model.num_timesteps, model._n_updates
                    model._last_obs = None
                    model.learn(budget, callback=[records, NativeDurationCallback()],reset_num_timesteps=False)
                    advanced = (view.native_frames-start_frames).astype(int)
                    if model.num_timesteps-start_steps != budget or model._n_updates <= start_updates:
                        raise RuntimeError('student PPO quota/update mismatch')
                    state['native_frames'] += int(advanced.sum())
                    state['phases'].append(dict(phase='ppo',decisions=budget,native_per_lane=advanced.tolist(),
                        frames=int(advanced.sum()),updates=model._n_updates-start_updates,teacher_frames_in_ppo=0))
                    model.rollout_buffer.reset()
                    state['phase'] = 'teacher'
                    checkpoint()
                if state['phase'] == 'teacher':
                    alpha = TakeoverSchedule(state['evaluations']).snapshot()
                    selected = bool(options['enabled'] and rng.random() < alpha['alpha'])
                    state['phases'].append(dict(phase='selection',selected=selected,schedule=alpha))
                    if selected:
                        row = command_episode(model,cfg,package,out,int(rng.integers(1,2**31)),teacher=True,
                            demos=state['demos'],frame_cap=options['native_frame_cap']-state['native_frames'],mask=mask)
                        state['native_frames'] += row['frames']
                        state['phases'].append(row)
                        if not state['demos'].rows:
                            raise RuntimeError('BLOCKED: teacher produced no trustworthy executed labels')
                    state['phase'] = 'bc'
                    checkpoint()
                if state['phase'] == 'bc':
                    while state['bc_cycle_updates'] < options['teacher_bc_updates_per_cycle'] and state['demos'].rows:
                        x,y,ids = state['demos'].sample(rng,options['bc_batch_size'],model.device)
                        row = bc.step(x,y)
                        state['phases'].append(dict(phase='bc',sample_ids=ids,**row))
                        state['bc_cycle_updates'] += 1
                        checkpoint()
                    model.rollout_buffer.reset()
                    state['bc_cycle_updates'] = 0
                    state['phase'] = 'evaluation'
                    checkpoint()
                if state['phase'] == 'evaluation':
                    if (state['cycle']+1) % options['evaluation_interval'] == 0:
                        row = command_episode(model,cfg,package,out,int(rng.integers(1,2**31)),teacher=False,
                            demos=state['demos'],frame_cap=options['native_frame_cap']-state['native_frames'],mask=mask)
                        state['native_frames'] += row['frames']
                        state['phases'].append(row)
                        schedule = TakeoverSchedule(state['evaluations'])
                        schedule.add(f"eval-{len(state['evaluations'])}",row['outcome'],teacher_frames=0,policy_hash=row['policy_hash'])
                        state['evaluations'] = schedule.history
                    state['cycle'] += 1
                    state['phase'] = 'ppo'
                    checkpoint()
            report.update(status='PASS_COMMAND_TRAINING',cycle=state['cycle'],native_frames=state['native_frames'],
                ppo_decisions=model.num_timesteps,ppo_updates=model._n_updates,bc_updates=bc.updates,
                phases=state['phases'],schedule=TakeoverSchedule(state['evaluations']).snapshot(),
                demo_rows=len(state['demos'].rows),policy_hash=parameter_hash(model.policy))
    except BaseException as error:
        report.update(status='BLOCKED' if 'BLOCKED:' in str(error) else 'FAIL',error=repr(error))
        raise
    finally:
        report['seconds'] = time.perf_counter()-started
        (out/'report.json').write_text(json.dumps(report,indent=2,default=json_scalar),encoding='utf-8')


if __name__ == '__main__':
    main()
