"""Bounded paired PPO experiment: HP/terminal versus spirit-potential shaping.

Only RL reward composition changes. Existing native backend, input executor,
history, recurrent PPO and checkpoint machinery are reused without modification.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import psutil
import torch
from omegaconf import OmegaConf
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.logger import configure

from event_bc import package, private_game
from finetune_event_choice import native_view, terminal_row
from train_action63 import AuditCallback
from train_factual_churn_audit import DecisionCount, save_verified
from train_factual_history_bc import pin_sources
from train_response_window import zero_state
from soku_rl.rl.combat_branch_bc import ActualRecurrentHistory
from soku_rl.rl.cross_teaching import OriginalGodPolicy
from soku_rl.rl.factual_history_ppo import FactualHistoryPPO, FactualHistoryView
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.pressure_curriculum import HoldBackPolicy, attach_pressure, independent_gae
from soku_rl.rl.pressure_curriculum import potential_delta
from soku_rl.rl.response_window_ppo import ResponseCallback
from soku_rl.rl.settlement_labels import sha256
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.source_training import tree_equal

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = Path('P:/SokuRL/models/PPO5000_261110/model.zip')
MODEL_SHA = '5b0448620180c808a4013a0c574148be9bc61d47cabdde1e87f90ceb780435a2'
ENVIRONMENT = ROOT / 'MATCH/models/PPO5000_261110/environment.yaml'
BRIDGE = Path('P:/SokuRL/runs/fresh-reset-new-roles-20261108/build/Release/SokuRLBridge.dll')
BRIDGE_SHA = '47ede4332ddd484ffab880044291ef69a0a10293ee1c8dc380d174ffc6193157'
TEMPLATE = ROOT / 'rl/runs/post-reboot-startup-20261101/game'
STORAGE = Path('P:/SokuRL/runs')
PLAN = ROOT/'rl/config/pressure_credit.json'


def existing_break_gate(out):
    root=Path('P:/SokuRL/runs/corner-holdback-ppo5000-vs-god-20261110-r4/god')
    rows=[]
    for path in sorted(root.glob('*/trace.jsonl')):
        previous=None
        for line in path.open(encoding='utf-8'):
            record=json.loads(line)
            if 'players' not in record:
                continue
            if previous is not None:
                for seat,(a,b) in enumerate(zip(previous['players'],record['players'])):
                    if b['action'] in (143,145) and a['action']!=b['action']:
                        rows.append(dict(game=path.parent.name,frame=record['frame'],seat=seat,
                            before=[a['spirit'],a['max_spirit']],after=[b['spirit'],b['max_spirit']],
                            current_only=.2*(a['spirit']-b['spirit'])/1000,
                            capacity_aware=potential_delta(a['spirit'],b['spirit'],False,.2,a['max_spirit'],b['max_spirit'])))
            previous=record
    if len(rows)!=8 or not all(r['capacity_aware']>=0 for r in rows):
        raise RuntimeError('Existing eight verified breaks failed shaping direction gate')
    atomic_json(out/'existing-break-gate.json',dict(status='PASS',cases=rows))


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def summary(rows):
    count = len(rows)
    if not count:
        return dict(games=0)
    fields = ('guard_crush_entries', 'hit_contacts', 'block_contacts', 'minimum_opponent_spirit')
    result = dict(games=count, outcomes=dict(Counter(row['outcome'] for row in rows)))
    for field in fields:
        result[field + '_mean'] = float(np.mean([r['pressure'][field] for r in rows]))
    result['frames_mean'] = float(np.mean([r['frame'] for r in rows]))
    result['base_return_mean'] = float(np.mean([r['pressure']['base_return'] for r in rows]))
    result['games_with_guard_crush'] = sum(r['pressure']['guard_crush_entries'] > 0 for r in rows)
    return result


class NumericAudit(BaseCallback):
    def __init__(self, out):
        super().__init__()
        self.out, self.records = out, []

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        b = self.model.rollout_buffer
        adv, ret = independent_gae(b.rewards, b.values, b.episode_starts, b.durations,
                                   b.bootstrap_values, b.bootstrap_dones, b.gamma, b.gae_lambda)
        critic_lam = getattr(b, 'critic_gae_lambda', b.gae_lambda)
        if critic_lam != b.gae_lambda:
            _, ret = independent_gae(b.rewards, b.values, b.episode_starts, b.durations,
                                    b.bootstrap_values, b.bootstrap_dones, b.gamma, critic_lam)
        ae, re = float(np.max(np.abs(adv-b.advantages))), float(np.max(np.abs(ret-b.returns)))
        if max(ae, re) > 1e-5 or not all(np.isfinite(x).all() for x in (adv, ret, b.values)):
            raise RuntimeError(f'Independent GAE/return gate failed: {ae}, {re}')
        row = dict(advantage_max_error=ae, return_max_error=re,
                   reward_min=float(b.rewards.min()), reward_max=float(b.rewards.max()),
                   value_mean=float(b.values.mean()), value_variance=float(b.values.var()),
                   return_mean=float(b.returns.mean()), return_variance=float(b.returns.var()),
                   advantage_mean=float(b.advantages.mean()), positive_advantage_fraction=float((b.advantages>0).mean()))
        self.records.append(row)
        if len(self.records) == 1:
            np.savez_compressed(self.out/'first-rollout.npz', rewards=b.rewards, values=b.values,
                                advantages=b.advantages, returns=b.returns, durations=b.durations,
                                episode_starts=b.episode_starts, bootstrap_values=b.bootstrap_values,
                                bootstrap_dones=b.bootstrap_dones, gamma=b.gamma, gae_lambda=b.gae_lambda,
                                actor_keep=b.actor_keep)


def prepare(out):
    if out.exists() or not out.resolve().is_relative_to(STORAGE.resolve()):
        raise ValueError('Fresh P-storage experiment directory required')
    if sha256(CHECKPOINT) != MODEL_SHA or sha256(BRIDGE) != BRIDGE_SHA:
        raise RuntimeError('Protected model or approved training Bridge identity mismatch')
    out.mkdir(parents=True)
    cfg = OmegaConf.to_container(OmegaConf.load(ENVIRONMENT), resolve=True)
    cfg['output'] = str(out)
    cfg['runtime'].update(game_directory=str(out/'game'), fresh_reset=True, fixed_weather='clear',
                          cards_disabled=True, record_replays=False,
                          command=[sys.executable, '-B', str(ROOT/'rl/tools/rollout_worker.py')])
    cfg['action63']['dagger']['enabled'] = False
    cfg['action63']['attack_entry_reward'] = None
    cfg['episode']['max_frames'] = 7200
    private_game(TEMPLATE, out/'game', bridge=BRIDGE)
    os.environ.update(SOKURL_GAME_DIR=str(out/'game'), SOKURL_ANIMATION_PLAYERS_ONLY='1',
                      SOKURL_COMPACT_OBSERVATION='0', SOKURL_COMBAT_PROVENANCE_V10='1')
    for key in ('SOKURL_FAST_RESET_PROVIDER', 'SOKURL_ISOLATED_GAME_ROOT'):
        os.environ.pop(key, None)
    OmegaConf.save(OmegaConf.create(cfg), out/'environment.yaml')
    return cfg


def evaluate(model, cfg, out, scripts, kinds):
    out.mkdir()
    identity = parameter_hash(model.policy)
    optimizer = model.policy.optimizer.state_dict()
    rows = []
    # Identical seed/seat/defender cases before/after, completely frozen and unshaped.
    with native_view(cfg, out, 'evaluation', 202611119, 1, scripts) as (raw, base, _):
        raw.auto_reset = False
        view = FactualHistoryView(base)
        attach_pressure(base, 0.)
        for kind in kinds:
            raw.opponents = [OriginalGodPolicy(scripts, '01_marisa_main.ai') if kind=='god'
                             else HoldBackPolicy(crouch=kind=='crouch')]
            for seed in (202611119, 202611120):
                for seat in (0, 1):
                    raw.player = seat
                    raw.rng = np.random.default_rng(seed ^ 0x51A7)
                    view.seed(seed)
                    obs, memory, starts = view.reset(), None, np.ones(1, bool)
                    model.policy.set_training_mode(False)
                    begun = time.perf_counter()
                    for _ in range(7201):
                        action, memory = model.predict(obs, state=memory, episode_start=starts, deterministic=True)
                        obs, rewards, done, infos = view.step(action)
                        starts = done
                        if done[0]:
                            row = terminal_row(infos[0])
                            row.update(defender=kind, seconds=time.perf_counter()-begun,
                                       pressure=infos[0]['training_context']['pressure'])
                            rows.append(row)
                            atomic_json(out/'report.json', dict(status='RUNNING', games=rows, summary=summary(rows)))
                            print('EVAL', kind, seat, row['outcome'], row['pressure'], flush=True)
                            break
                    else:
                        raise RuntimeError('Frozen evaluation exceeded native horizon')
    if parameter_hash(model.policy) != identity or not tree_equal(optimizer, model.policy.optimizer.state_dict()):
        raise RuntimeError('Frozen evaluation mutated model/Adam')
    atomic_json(out/'report.json', dict(status='PASS', games=rows, summary=summary(rows), parameter_hash=identity))
    return rows


def train(args):
    torch.set_num_threads(1)
    out = args.output.resolve()
    cfg = prepare(out)
    report = dict(status='PREPARING', pid=os.getpid(), process_created=psutil.Process().create_time(),
                  started=time.time(), coefficient=args.coefficient, seed=args.seed, target=args.target,
                  source_checkpoint=str(CHECKPOINT), source_sha256=MODEL_SHA,
                  games=[], cycles=[], total_training_games=0, lane_games=[0,0], milestones={})
    report_path = out/'report.json'
    atomic_json(report_path, report)
    try:
        if not 1 <= args.target <= 250:
            raise ValueError('Each arm is limited to250 including pilot')
        source = CHECKPOINT
        if args.previous:
            parent = read(args.previous/'report.json')
            source = args.previous/'final.zip'
            if (parent['status'] != 'PASS' or parent['coefficient'] != args.coefficient
                    or parent['seed'] != args.seed or sha256(source) != parent['final_sha256']):
                raise RuntimeError('Completed matching pilot required, never arbitrary latest')
            report.update(total_training_games=parent['total_training_games'],
                          lane_games=parent['lane_games'], parent=str(args.previous),
                          parent_checkpoint_sha256=sha256(source))
        initial_count = report['total_training_games']
        model = FactualHistoryPPO.load(source, device='cpu')
        if model.gamma != 1 or model.action_space.n != 63 or model.observation_space.shape != (1547,):
            raise RuntimeError('Exact current1547/63/gamma1 policy required')
        for forbidden in ('teacher_churn_batch', 'reference_batch', 'guard_bc'):
            if getattr(model, forbidden, None) is not None:
                raise RuntimeError('Unexpected auxiliary loss in pure PPO source: '+forbidden)
        report['settings'] = dict(learning_rate=model.lr_schedule(1), n_steps=model.n_steps,
            batch_size=model.batch_size, epochs=model.n_epochs, gamma=model.gamma,
            gae_lambda=model.gae_lambda, critic_gae_lambda=model.critic_gae_lambda,
            entropy=model.ent_coef, normalize_advantage=model.normalize_advantage,
            preserve_advantage_sign=getattr(model,'preserve_advantage_sign',False),
            clip=model.clip_range(1), max_grad_norm=model.max_grad_norm,
            source_timesteps=model.num_timesteps, source_updates=model._n_updates)
        scripts = package(ENVIRONMENT)
        pins = pin_sources(out)
        atomic_json(out/'experiment-plan.json',read(PLAN))
        if not args.previous:
            report['baseline'] = evaluate(model, cfg, out/'before', scripts, ['standing'])
        current = source
        for phase in range(2):
            remaining = args.target - report['total_training_games']
            if remaining <= 0:
                break
            lanes = 2 if remaining >= 2 and phase == 0 else 1
            quota = remaining-1 if lanes==2 else remaining
            folder = out/f'phase-{phase}'
            folder.mkdir()
            previous_count = report['total_training_games']
            previous_lane_counts = list(report['lane_games'])
            with native_view(cfg, folder, 'student', args.seed+phase, lanes, scripts) as (raw, base, backend):
                raw.opponents = [HoldBackPolicy()]
                # Per-lane episode schedules remain paired even if episode durations differ.
                reset_original = raw._reset_slots
                next_games = list(report['lane_games'])
                tail_seat = int(np.argmin(next_games))
                if lanes==1:
                    raw.player = tail_seat
                def reset(seeds):
                    scheduled = {}
                    for lane in seeds:
                        index = lane if lanes==2 else tail_seat
                        scheduled[lane] = int(np.random.SeedSequence([args.seed, index, next_games[index]]).generate_state(1)[0])
                        next_games[index] += 1
                    return reset_original(scheduled)
                raw._reset_slots = reset
                view = FactualHistoryView(base)
                attach_pressure(base, args.coefficient)
                model = FactualHistoryPPO.load(current, env=view, device='cpu', force_reset=True)
                zero_state(model, lanes)
                torch.manual_seed(args.seed+previous_count)
                np.random.seed(args.seed+previous_count)
                model.set_logger(configure(str(folder/'scalars'), ['csv']))
                response = ResponseCallback(base, narrow_stun=True, apply_response_filter=False)
                actions, audit = DecisionCount(response), AuditCallback(folder, limit=quota)
                history, numeric = ActualRecurrentHistory(), NumericAudit(folder)
                callbacks = CallbackList([history, response, actions, audit, numeric])
                report.update(status='TRAINING', runtime_identity=backend.identity, phase=phase)
                atomic_json(report_path, report)
                while len(audit.episodes) < quota:
                    if len(report['cycles']) >= 3000:
                        raise RuntimeError('Finite3000 rollout safety cap reached')
                    if (out/'STOP').exists():
                        raise RuntimeError('Explicit STOP requested; evidence/checkpoint retained')
                    before = parameter_hash(model.policy)
                    head_before = model.policy.action_net.weight.detach().clone()
                    old_updates = model._n_updates
                    begun = time.perf_counter()
                    model.learn(model.n_steps*lanes, callback=callbacks, reset_num_timesteps=False)
                    full = model.rollout_buffer.full
                    after = parameter_hash(model.policy)
                    head_delta = float((model.policy.action_net.weight.detach()-head_before).norm())
                    if full:
                        if after==before or model._n_updates <= old_updates or head_delta==0:
                            raise RuntimeError('Actor/PPO did not update')
                        history.refresh(model)
                    elif after!=before or model._n_updates!=old_updates:
                        raise RuntimeError('Partial final buffer changed model')
                    report['total_training_games'] = previous_count+len(audit.episodes)
                    report['lane_games'] = [previous_lane_counts[i]+sum(r['learner_seat']==i for r in audit.episodes) for i in (0,1)]
                    if report['total_training_games'] > args.target:
                        raise RuntimeError('Budget exceeded')
                    row = dict(full_rollout=full, seconds=time.perf_counter()-begun,
                               games=report['total_training_games'], transitions=model.num_timesteps,
                               updates=model._n_updates, parameter_hash=after,
                               actor_head_delta_l2=head_delta,
                               numerics=numeric.records[-1] if full else None,
                               scalars={k:float(v) for k,v in model.logger.name_to_value.items() if isinstance(v,(int,float,np.number))})
                    report['cycles'].append(row)
                    report['games'] = [*report.get('completed_phases',[]), *audit.episodes]
                    report['actions'] = dict(actions.actions)
                    model.logger.dump(model.num_timesteps)
                    if len(report['cycles'])%10==0 or not full or report['total_training_games']>=args.target:
                        model.save(folder/'latest.zip')
                    for milestone in (50,100,150,200):
                        if report['total_training_games']>=milestone and str(milestone) not in report['milestones']:
                            path = out/f'games-{report["total_training_games"]}.zip'
                            model.save(path)
                            report['milestones'][str(milestone)] = dict(actual=report['total_training_games'], path=str(path), sha256=sha256(path))
                    atomic_json(report_path, report)
                    print('PPO', args.coefficient, report['total_training_games'], len(report['cycles']), flush=True)
                report['completed_phases'] = report['games']
                current = folder/'final.zip'
                model = save_verified(model, current)
            if sha256(out/'game/modules/SokuRLBridge/SokuRLBridge.dll') != BRIDGE_SHA:
                raise RuntimeError('Private DLL restoration mismatch')
        if report['total_training_games'] != args.target:
            raise RuntimeError('Incomplete training quota')
        model = save_verified(model, out/'final.zip')
        report.update(status='EVALUATING', added_training_games=args.target-initial_count,
                      final_sha256=sha256(out/'final.zip'))
        atomic_json(report_path,report)
        if not args.pilot:
            reference=FactualHistoryPPO.load(CHECKPOINT,device='cpu')
            report['reference_transfer'] = evaluate(reference,cfg,out/'reference-transfer',scripts,['crouch','god'])
            report['evaluation'] = evaluate(model,cfg,out/'after',scripts,['standing','crouch','god'])
            report['evaluation_summary'] = {kind:summary([r for r in report['evaluation'] if r['defender']==kind]) for kind in ('standing','crouch','god')}
        if sha256(CHECKPOINT)!=MODEL_SHA or any(sha256(ROOT/path)!=digest for path,digest in pins.items()):
            raise RuntimeError('Protected model or fixed source changed')
        report.update(status='PASS', finished=time.time(), numerical_gate='PASS',
                      learning_claim='Not inferred from engineering pass; compare frozen before/after and control.')
    except BaseException as error:
        report.update(status='BLOCKED', error=repr(error), traceback=traceback.format_exc(), finished=time.time())
        raise
    finally:
        atomic_json(report_path,report)


def controller(args):
    out = args.output.resolve()
    if out.exists() or not out.is_relative_to(STORAGE.resolve()):
        raise ValueError('Fresh P controller directory required')
    out.mkdir(parents=True)
    atomic_json(out/'experiment-plan.json',read(PLAN))
    existing_break_gate(out)
    report = dict(status='STARTING', pid=os.getpid(), process_created=psutil.Process().create_time(),
                  started=time.time(), max_total_training_games=500, children=[], actual_completed=0)
    atomic_json(out/'controller.json',report)
    try:
        for stage,target in (('pilot',4),('main',250)):
            children=[]
            for arm,coefficient in (('A',0.),('B',.2)):
                folder=out/f'{arm}-{stage}'
                command=[sys.executable,'-B','-X','utf8',str(ROOT/'rl/run.py'),'train_pressure_curriculum',
                         '--output',str(folder),'--coefficient',str(coefficient),'--target',str(target),'--seed',str(args.seed)]
                command += ['--pilot'] if stage=='pilot' else ['--previous',str(out/f'{arm}-pilot')]
                with (out/f'{arm}-{stage}.stdout.log').open('wb') as stdout, (out/f'{arm}-{stage}.stderr.log').open('wb') as stderr:
                    child=subprocess.Popen(command,cwd=ROOT,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
                children.append(child)
                report['children'].append(dict(arm=arm,stage=stage,pid=child.pid,command=command,run=str(folder)))
            report['status']=stage.upper()
            atomic_json(out/'controller.json',report)
            codes=[child.wait(timeout=24*3600) for child in children]
            if any(codes):
                raise RuntimeError(f'{stage} child failed: {codes}; no automatic restart')
            stages=[read(out/f'{arm}-{stage}'/'report.json') for arm in ('A','B')]
            if any(r['status']!='PASS' or r['total_training_games']!=target for r in stages):
                raise RuntimeError('Stage completion identity/budget failure')
            report['actual_completed']=sum(r['total_training_games'] for r in stages)
            if stage=='pilot':
                pressure=[r['context']['pressure'] for r in stages[1]['games']]
                if not any(r['positive']>0 for r in pressure):
                    raise RuntimeError('No spirit-shaping exposure in pilot; do not spend remaining budget')
                if stages[0]['settings'] != stages[1]['settings']:
                    raise RuntimeError('Paired optimizer/config contracts differ')
                report['pilot_gate']='PASS: real PPO updates, exact GAE, nonzero shaping, terminal settlement, save/load'
            else:
                report['comparison']={arm:stages[i]['evaluation_summary'] for i,arm in enumerate(('A','B'))}
        report.update(status='COMPLETE',finished=time.time())
    except BaseException as error:
        report.update(status='BLOCKED',error=repr(error),traceback=traceback.format_exc(),finished=time.time())
        raise
    finally:
        atomic_json(out/'controller.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--controller',action='store_true')
    p.add_argument('--coefficient',type=float,choices=(0.,.2),default=0.)
    p.add_argument('--target',type=int,default=250)
    p.add_argument('--seed',type=int,default=2026111101)
    p.add_argument('--previous',type=Path)
    p.add_argument('--pilot',action='store_true')
    a=p.parse_args()
    controller(a) if a.controller else train(a)
