"""Bounded native student PPO -> source-intention BC cycles, no takeover."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from collections import Counter

import numpy as np
from omegaconf import OmegaConf
import torch
from stable_baselines3.common.logger import configure

from train_takeover import game_view
from train_cross_teaching import StudentEpisodeCallback
from game_runtime.identity import fingerprints
from soku_rl.policy.god.package import ScriptPackage
from soku_rl.rl.command_supervision import StudentTeacherPPO
from soku_rl.rl.cross_teaching import OriginalGodPolicy, TeacherInputAdapter
from soku_rl.rl.frame_decisions import DurationRolloutBuffer
from soku_rl.rl.shadow_dagger import ShadowDangerView
from soku_rl.rl.source_training import CONTRACT, TrainingSourceDAgger, tree_equal
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.takeover_training import ActorBC, save_bundle, restore_bundle
from soku_rl.rl.combat_migration import migrate_combat_student
from soku_rl.rl.danger_tokens import DangerLayout
from soku_rl.env.observation.danger_field import DangerConfig
from soku_rl.env.reward import CombatRewardConfig

ROOT = Path(__file__).resolve().parents[2]


class RecordedActorBC(ActorBC):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.batch_targets=[]

    def step(self,observations,actions,**kwargs):
        result=super().step(observations,actions,**kwargs)
        if result['updated']:self.batch_targets.append([int(a) for a in actions.detach().cpu().tolist()])
        return result


class StudentAuditCallback(StudentEpisodeCallback):
    def _on_rollout_start(self):
        self.start_hash = parameter_hash(self.model.policy)
        self.actions = []

    def _on_step(self):
        if parameter_hash(self.model.policy) != self.start_hash:
            raise RuntimeError('policy changed during on-policy student rollout')
        actual = self.locals['actions'].reshape(-1).astype(np.int64)
        for lane, info in enumerate(self.locals['infos']):
            if (info.get('actor_source') != 'student'
                    or info.get('decision_action') != int(actual[lane])):
                raise RuntimeError('PPO proposal/executed command source mismatch')
        self.actions.append(actual.copy())
        return super()._on_step()

    def _on_rollout_end(self):
        buffer = self.model.rollout_buffer
        expected = np.stack(self.actions)
        if (not buffer.full or expected.shape != (self.model.n_steps, self.model.n_envs)
                or not np.array_equal(buffer.actions[:, :, 0], expected)):
            raise RuntimeError('PPO buffer differs from executed student decisions')
        self.rollout_audit = dict(policy_hash=self.start_hash, student_only=True,
                                 actions_sha256=hashlib.sha256(expected.tobytes()).hexdigest(),
                                 transitions=int(expected.size),
                                 native_frames=buffer.durations.sum(axis=0).tolist())


def discard_quota_tail(guide, model, cycle):
    """An episode limit may end collection early; never train the partial tail."""
    start=guide.active_cycle
    if start is None or model.rollout_buffer.full:
        raise RuntimeError('only an unfinished collection can be discarded at episode quota')
    if (parameter_hash(model.policy)!=start['policy'] or model._n_updates!=start['updates']
            or len(guide.cycle_audits)!=cycle):
        raise RuntimeError('partial rollout changed policy or PPO update counters')
    result=dict(decisions=model.num_timesteps-start['timesteps'],
                buffered_steps=model.rollout_buffer.pos,discarded_teacher_labels=len(guide.samples),
                policy_unchanged=True,ppo_updates=0,bc_updates=0,
                reason='STUDENT_GAME_QUOTA_NO_UPDATE_ON_PARTIAL_ROLLOUT')
    guide.samples.clear();guide.probes.clear();guide.active_cycle=None
    model.rollout_buffer.reset()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--observation', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--label-contract', choices=[CONTRACT], required=True)
    parser.add_argument('--source-query-schedule',choices=['legacy_per_frame','student_boundary'],default='legacy_per_frame')
    parser.add_argument('--attack-requests',action='store_true')
    parser.add_argument('--fresh-query-recovery',action='store_true',
                        help='Opt in to fresh teacher scans after interrupts; requires actual student boundaries.')
    parser.add_argument('--migrate-combat-state',action='store_true',
                        help='Explicitly expand an old danger-token checkpoint; resets PPO optimizer moments.')
    parser.add_argument('--damage-goal-config',type=Path,
                        help='Optional RL-only damage-goal reward override; never changes native HP.')
    parser.add_argument('--preflight-decisions',type=int,choices=[0,512],default=0)
    parser.add_argument('--cycles',type=int,choices=range(1,17),default=2,
                        help='Bounded PPO/BC rollout cycles (512 student transitions each).')
    parser.add_argument('--student-games',type=int,
                        help='Stop on completed student episode quota, not rollout count.')
    parser.add_argument('--max-cycles',type=int,
                        help='Explicit finite safety cap required with --student-games.')
    args = parser.parse_args()
    if ((args.student_games is None)!=(args.max_cycles is None)
            or (args.student_games is not None and
                (not 1<=args.student_games<=200 or not 1<=args.max_cycles<=1600))):
        parser.error('student-games1..200 requires an explicit max-cycles1..1600')
    cycle_budget=args.max_cycles if args.student_games is not None else args.cycles
    out = args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs'):
        raise ValueError('new project-local output required')
    cfg = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    if args.damage_goal_config is not None:
        goal=OmegaConf.to_container(OmegaConf.load(args.damage_goal_config),resolve=True)
        if set(goal)!={'damage_goal_milestone','damage_goal_win','damage_goal_bonus_fraction'}:
            raise ValueError('damage-goal override must contain exactly its three reward fields')
        cfg['episode']['combat_reward'].update(goal)
        CombatRewardConfig(**cfg['episode']['combat_reward'])
    obs = OmegaConf.to_container(OmegaConf.load(args.observation), resolve=True)
    combat_state=obs.get('combat_state',False)
    layout=DangerLayout(obs['special_slots'],DangerConfig(**obs['danger']),combat_state)
    if args.migrate_combat_state and not combat_state:
        raise ValueError('migration flag requires combat-state observation configuration')
    if (cfg['num_envs'] != 2 or cfg['runtime']['fixed_weather'] != 'clear'
            or not cfg['runtime']['cards_disabled'] or obs['control']['decision_frames'] != 4):
        raise ValueError('two balanced seats, Clear, no cards and existing4F required')
    cfg['runtime']['command'] = [str(ROOT/'.venv/python.exe'), '-B', str(ROOT/'rl/tools/rollout_worker.py')]
    cfg['runtime']['fresh_reset'] = True
    cfg['algorithm']['opponents'] = [dict(name='original-god', probability=1.,
        setup=dict(character=0, palette=0, deck=0),
        policy=dict(kind='rule', name='pressure', rules=cfg['rules']))]
    spec = cfg['rl']['kickstarting']['teacher']
    package = ScriptPackage(ROOT/spec['package'], ROOT/spec['api_source'])
    original_sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    torch.set_num_threads(int(cfg['rl']['cpu_threads']))
    out.mkdir(parents=True)
    OmegaConf.save(OmegaConf.create(cfg), out/'effective.yaml')
    report = dict(status='RUNNING', contract=args.label_contract, cycles=[], source=fingerprints(),
                  cycle_budget=cycle_budget, student_transition_budget=cycle_budget*512,
                  maximum_native_frame_budget=cycle_budget*512*4,
                  student_game_target=args.student_games,
                  checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=original_sha,
                  teacher=package.fingerprint, teacher_action_overrides=0,
                  limits=['Intention targets, not a complete legal-action or native-acceptance table.',
                          'Explicit finite cycle budget; no automatic extension or policy-strength claim.',
                          'No default trainer gate changed; unknown/compound/release targets stay masked.'])
    start = time.perf_counter()
    guide = None
    try:
        with game_view(cfg, out, 'student', args.seed, num_envs=2) as (raw, interface, backend):
            raw.player = 'balanced'
            raw.opponents = [OriginalGodPolicy(package, '00_reimu_main.ai')]
            raw.env = TeacherInputAdapter(raw.env)
            guide = TrainingSourceDAgger(package, spec, interface, seed=args.seed, out=out,
                batch_size=32, max_bc_steps=4, max_kl=.005,query_schedule=args.source_query_schedule,
                attack_requests=args.attack_requests,fresh_query_recovery=args.fresh_query_recovery,
                observation_width=layout.width)
            view = ShadowDangerView(raw, interface, package, supervisor=guide,
                special_slots=obs['special_slots'], danger=obs['danger'],combat_state=combat_state)
            if args.migrate_combat_state:
                source=StudentTeacherPPO.load(args.checkpoint,device='cpu')
                model=migrate_combat_student(source,view)
                report['observation_migration']=model.combat_migration
            else:
                model = StudentTeacherPPO.load(args.checkpoint, env=view, device='cpu', force_reset=True,
                    rollout_buffer_class=DurationRolloutBuffer, rollout_buffer_kwargs={})
            if (model.action_space.n != 620 or model.observation_space.shape != (layout.width,)
                    or model.n_steps != 256 or model.n_envs != 2 or model.gamma != 1):
                raise ValueError('version-matched observation/620/4F and256-step two-lane checkpoint required')
            model.set_random_seed(args.seed)
            model.set_logger(configure(str(out/'scalars'), ['csv']))
            bc = RecordedActorBC(model, .1, .001)
            model.command_supervision = guide, bc
            callback = StudentAuditCallback(out,limit=args.student_games)
            report['ppo'] = dict(n_steps=model.n_steps, n_epochs=model.n_epochs,
                batch_size=model.batch_size, gamma=model.gamma, gae_lambda=model.gae_lambda,
                learning_rate=model.learning_rate, seed=args.seed, num_envs=2)
            initial_steps, initial_updates = model.num_timesteps, model._n_updates
            report['historical_counters'] = dict(timesteps=initial_steps, updates=initial_updates)
            identity = json.loads(json.dumps(dict(contract=CONTRACT, actions=620,
                observation=view.observation_contract(), teacher=package.fingerprint,
                environment_reward=cfg['episode']['combat_reward'])))
            previous = parameter_hash(model.policy)
            if args.preflight_decisions:
                pre_frames=view.native_frames.copy()
                observations=view.reset()
                for _ in range(args.preflight_decisions):
                    actions,_=model.predict(observations,deterministic=False)
                    observations,_,_,_=view.step(actions)
                if parameter_hash(model.policy)!=previous or bc.updates:
                    raise RuntimeError('diagnostic preflight changed student weights')
                report['preflight']=dict(decisions=args.preflight_decisions*2,
                    native_frames=(view.native_frames-pre_frames).tolist(),weights_unchanged=True,
                    discarded_labels=len(guide.samples),excluded_from_ppo=True)
                guide.samples.clear();guide.probes.clear()
                model._last_obs=None  # next learn performs a real fresh Reset
            report['training_counts_before']=dict(guide.counts)
            for cycle in range(cycle_budget):
                before_frames = view.native_frames.copy()
                bc_at=len(bc.batch_targets)
                guide.begin_cycle(model)
                t = time.perf_counter()
                model.learn(model.n_steps*2, callback=callback, reset_num_timesteps=False)
                if args.student_games is not None and len(callback.episodes)>=args.student_games:
                    tail=discard_quota_tail(guide,model,cycle)
                    tail.update(native_frames=(view.native_frames-before_frames).tolist())
                    report['quota_tail']=tail
                    manifest=save_bundle(out/'quota-final',model,bc,
                        dict(next_cycle=cycle,online_supervision=guide.save_state(),
                             student_games_completed=len(callback.episodes),student_game_target=args.student_games,
                             student_episodes=callback.episodes,quota_tail=tail),identity)
                    report['latest_bundle']=str(manifest)
                    report['quota_reached']=True
                    break
                if len(guide.cycle_audits) != cycle+1:
                    raise RuntimeError('one PPO/BC cycle required per learn call')
                audit = guide.cycle_audits[-1]
                update = guide.updates[-1]
                if (callback.rollout_audit['policy_hash'] != previous
                        or audit['policy_before_ppo'] != previous
                        or not audit['ppo_actor_changed'] or not audit['ppo_critic_changed']
                        or not audit['bc_actor_changed'] or update['bc_updates'] < 1):
                    raise RuntimeError('BLOCKED: expected fresh student PPO and ActorBC changes not verified')
                record = dict(cycle=cycle, seconds=time.perf_counter()-t, audit=audit, update=update,
                    rollout=callback.rollout_audit, seats=list(raw.players.values()),
                    native_frames=(view.native_frames-before_frames).tolist(),
                    ppo_metrics={k:float(v) for k,v in model.logger.name_to_value.items()
                                 if k.startswith('train/') and isinstance(v,(int,float,np.number))})
                # A rejected final KL step is rolled back by the shared supervisor.
                # Count only its accepted prefix, not every attempted optimizer call.
                record['bc_accepted_target_presentations']=dict(Counter(
                    target for batch in bc.batch_targets[bc_at:bc_at+update['bc_updates']] for target in batch))
                if sorted(record['seats']) != [0, 1]:
                    raise RuntimeError('balanced left/right learner seats missing')
                report['cycles'].append(record)
                report['student_games_completed']=len(callback.episodes)
                manifest = save_bundle(out/f'cycle-{cycle:04d}', model, bc,
                    dict(next_cycle=cycle+1, online_supervision=guide.save_state(),
                         student_games_completed=len(callback.episodes),student_game_target=args.student_games,
                         student_episodes=callback.episodes), identity)
                previous = parameter_hash(model.policy)
                report['latest_bundle'] = str(manifest)
                (out/'progress.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            if args.student_games is not None and not report.get('quota_reached'):
                raise RuntimeError('BLOCKED: finite cycle cap reached before student game quota')
            # Bundle validation restores RNG and weights but never resumes a live
            # Lua stack or reuses an already-consumed PPO rollout.
            loader = lambda path, env, device: StudentTeacherPPO.load(path, env=env, device=device,
                force_reset=True, rollout_buffer_class=DurationRolloutBuffer, rollout_buffer_kwargs={})
            restored, restored_bc, state = restore_bundle(manifest, view, 'cpu', identity, .1, .001,
                                                          model_loader=loader)
            if (parameter_hash(restored.policy) != previous or restored_bc.updates != bc.updates
                    or not tree_equal(restored.policy.optimizer.state_dict(), model.policy.optimizer.state_dict())
                    or not tree_equal(restored_bc.optimizer.state_dict(), bc.optimizer.state_dict())):
                raise RuntimeError('bundle policy/optimizer restore mismatch')
            replacement = TrainingSourceDAgger(package, spec, interface, seed=args.seed,
                batch_size=32, max_bc_steps=4, max_kl=.005,query_schedule=args.source_query_schedule,
                attack_requests=args.attack_requests,fresh_query_recovery=args.fresh_query_recovery,
                observation_width=layout.width)
            replacement.restore_state(state['online_supervision'])
            if (replacement.actors or replacement.samples or replacement.active_cycle is not None
                    or len(replacement.replay) != len(guide.replay)
                    or replacement.completed_rollouts != len(report['cycles'])
                    or not tree_equal(replacement.rng.bit_generator.state, guide.rng.bit_generator.state)):
                raise RuntimeError('supervisor phase-boundary restore mismatch')
            # A clean reset uses restored weights; teacher plans are rebuilt only
            # from real frame zero, never reconstructed from an old coroutine.
            view.supervisor = replacement
            restored.command_supervision = replacement, restored_bc
            observations = view.reset()
            first_actions, _ = restored.predict(observations, deterministic=False)
            observations, _, _, _ = view.step(first_actions)
            if (parameter_hash(restored.policy) != previous or len(replacement.actors) != 2):
                raise RuntimeError('restored fresh-episode control changed weights or lost teachers')
            report['restore'] = dict(policy=True, ppo_optimizer=True, bc_optimizer=True,
                replay=True, sampler_rng=True, fresh_native_reset=True, stale_lua_restored=False,
                first_student_actions=first_actions.tolist())
            report.update(status=('PASS_TWO_NATIVE_PPO_BC_CYCLES_AND_BOUNDARY_RESTORE'
                                 if args.student_games is None and args.cycles==2 else 'PASS_BOUNDED_NATIVE_PPO_BC_AND_BOUNDARY_RESTORE'),
                student_transitions=model.num_timesteps-initial_steps,
                ppo_epoch_delta=model._n_updates-initial_updates, bc_updates=bc.updates,
                episodes=callback.episodes)
            if args.student_games is not None:
                report.update(status='PASS_STUDENT_GAME_QUOTA_AND_BOUNDARY_RESTORE',
                              student_games_completed=len(callback.episodes),
                              simultaneous_terminal_excess=max(0,len(callback.episodes)-args.student_games))
            report['bc_target_presentations']=dict(sum((Counter(c['bc_accepted_target_presentations'])
                for c in report['cycles']),Counter()))
    except BaseException as error:
        report.update(status='BLOCKED' if str(error).startswith('BLOCKED:') else 'FAIL', error=repr(error))
        raise
    finally:
        report['wall_seconds'] = time.perf_counter()-start
        report['original_checkpoint_unchanged'] = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() == original_sha
        if guide is not None:
            report['supervisor'] = guide.report()
        (out/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
