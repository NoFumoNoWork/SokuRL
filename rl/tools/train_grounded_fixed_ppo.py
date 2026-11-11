"""Fixed role/seat grounded PPO scheduling; explicit receipt recovery, fresh games.

Only scheduling/checkpoint accounting differs from train_grounded_ppo. No native
process is started on import. A stopped report charges even episodes newer than
the selected model, with the lost optimization work recorded explicitly.
"""
import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import traceback

import numpy as np
import train_grounded_ppo as original
from train_grounded_ppo import (
    ROOT, STORAGE, ROLES, BRIDGE, BRIDGE_SHA, ENVIRONMENT, REWARD_PARENT, TEMPLATE,
    check_hash, digest, read_json, load_model, save_verified, rng_state, restore_rng,
    preserve_rng, effective_settings, measure_update, native_processes,
)

SCHEMA = 'grounded_fixed_seat_course_v1'
SEAT_RULE = 'fixed_role_seat_v1'
GIB = 1024**3


def pair_counts(games, target=800):
    """Accept the legacy prefix, then independent ordered streams per role/seat."""
    if type(target) is not int or not 8 <= target <= 800 or target % 8:
        raise ValueError('Target must be divisible by eight, in8..800')
    counts = [[0, 0] for _ in ROLES]
    seen = set()
    fixed_seen = False
    for row in games:
        ctx, seat = row['context'], row['learner_seat']
        role, ordinal = ctx['grounded_role_index'], ctx['grounded_episode_index']
        if (type(role) is not int or not 0 <= role < 4 or type(seat) is not int or seat not in (0, 1)
                or type(ordinal) is not int or ordinal < 0 or ctx['grounded_role'] != ROLES[role]['name']):
            raise ValueError('Invalid completed role/seat identity')
        pair_index = counts[role][seat]
        if ctx.get('seat_rule') == SEAT_RULE:
            fixed_seen = True
            if (ctx.get('grounded_pair_episode_index') != pair_index
                    or ctx.get('grounded_lane_id') != 2*role+seat
                    or ordinal != 2*pair_index + ((seat-role) % 2)):
                raise ValueError('Fixed pair ledger has a gap, duplicate or wrong ordinal')
        elif fixed_seen or ordinal != sum(counts[role]) or seat != (role+ordinal) % 2:
            raise ValueError('Invalid legacy alternating-seat prefix')
        if (role, ordinal) in seen:
            raise ValueError('Duplicate completed episode')
        seen.add((role, ordinal))
        match = ctx['match']
        if (match[f'player_{seat}']['character'] != 1
                or match[f'player_{1-seat}']['character'] != ROLES[role]['character']
                or ('player' in ctx and ctx['player'] != seat)):
            raise ValueError('Completed native matchup differs from assigned role/seat')
        counts[role][seat] += 1
        if counts[role][seat] > target//8:
            raise ValueError('Completed role/seat quota exceeded')
    return counts


def active_pairs(games, target, max_lanes=8, preferred=()):
    counts = pair_counts(games, target)
    if max_lanes not in (4, 8):
        raise ValueError('Only four or eight fixed-seat lanes supported')
    # Four-lane mode prefers one lane per role. Each remains on its chosen seat
    # for its entire remaining quota; a second seat needs one cold transition.
    candidates = [sorted((s for s in (0, 1) if counts[r][s] < target//8),
                         key=lambda s: (counts[r][s], s)) for r in range(4)]
    ordered = [(r, seats[rank]) for rank in (0, 1)
               for r, seats in enumerate(candidates) if len(seats) > rank]
    kept = [pair for pair in preferred if pair in ordered]
    return tuple((kept + [pair for pair in ordered if pair not in kept])[:max_lanes])


def choose_lanes(requested, available_bytes):
    # Conservative admission estimate; actual headroom is checked again after
    # native startup and each rollout. This is not a measured RAM guarantee.
    for lanes in ((8, 4) if requested == 'auto' else (int(requested),)):
        if available_bytes >= (2 + 1 + .5*lanes)*GIB:
            return lanes
    raise RuntimeError('Insufficient startup memory for four lanes plus2GiB reserve')


class FixedSeatStarts:
    def __init__(self, raw, scripts, games, target, seed, *, max_lanes=8,
                 opponents=None, setups=None, process_snapshot=None, pairs=None):
        from soku_rl.rl.curriculum import FixedOpponentSchedule
        self.raw, self.original = raw, raw._reset_slots
        self.pairs = active_pairs(games, target, max_lanes, pairs or ())
        self.completed = pair_counts(games, target)
        self.target, self.quota, self.seed = target, target//8, seed
        self.opened = [0]*len(self.pairs)
        self.current, self.previous, self.reset_metrics = {}, {}, []
        self.process_snapshot = process_snapshot
        self.stop_after_step = False
        if opponents is None:
            from soku_rl.rl.cross_teaching import OriginalGodPolicy
            from soku_rl.rl.passive_opponents import PassiveOpponent
            opponents = [OriginalGodPolicy(scripts, r['script']) for r in ROLES[:3]]
            opponents.append(PassiveOpponent('evasive_keepaway'))
        if setups is None:
            from soku_rl.env.match import PlayerSetup
            setups = [PlayerSetup(r['character'], 0, 0) for r in ROLES]
        raw.opponents, raw.setups = list(opponents), list(setups)
        owner = self

        class Schedule(FixedOpponentSchedule):
            def observe(self, context, info):
                if context['grounded_pair_episode_index'] + 1 >= owner.quota:
                    owner.stop_after_step = True
                    raw.auto_reset = False
                return {}

        raw.curriculum = Schedule()
        raw.auto_reset = True
        raw._reset_slots = self.reset

    def reset(self, seeds):
        for slot in seeds:
            role, seat = self.pairs[slot]
            index = self.completed[role][seat] + self.opened[slot]
            if self.stop_after_step or index >= self.quota:
                raise RuntimeError('Refusing game beyond fixed pair quota')
            ordinal = 2*index + ((seat-role) % 2)
            world, opponent = np.random.SeedSequence([self.seed, role, ordinal]).generate_state(2)
            old_rng = self.raw.rng
            self.raw.rng = np.random.default_rng(int(opponent))
            self.raw.player = seat
            self.raw.probabilities = np.eye(4)[role]
            before = self.process_snapshot() if self.process_snapshot else None
            begun = time.perf_counter()
            try:
                self.original({slot:int(world)})
            finally:
                self.raw.rng = old_rng
            elapsed = time.perf_counter()-begun
            after = self.process_snapshot() if self.process_snapshot else None
            self.reset_metrics.append(dict(slot=slot, lane_id=2*role+seat, seat=seat,
                role=ROLES[role]['name'], episode_index=ordinal, seconds=elapsed,
                first_in_phase=self.opened[slot] == 0, pids_before=before, pids_after=after,
                process_set_stable=None if before is None else before == after))
            self.previous[slot] = self.current.get(slot)
            self.current[slot] = dict(character=ROLES[role]['character'],
                                      profile=ROLES[role]['profile'], seat=seat)
            self.opened[slot] += 1
            self.raw.episode_context[slot].update(grounded_role=ROLES[role]['name'],
                grounded_role_index=role, grounded_episode_index=ordinal,
                grounded_pair_episode_index=index, grounded_lane_id=2*role+seat, seat_rule=SEAT_RULE)

    def snapshot(self):
        return [dict(slot=s, lane_id=2*r+seat, role=ROLES[r]['name'], seat=seat,
                     current=ROLES[r]['character'], character=ROLES[r]['character'],
                     profile=ROLES[r]['profile'], previous=self.previous.get(s), opened=self.opened[s])
                for s, (r, seat) in enumerate(self.pairs)]

    def discarded(self, games):
        counts = pair_counts(games, self.target)
        return [dict(slot=s, lane_id=2*r+seat, role=ROLES[r]['name'], seat=seat,
                     pair_episode_index=self.completed[r][seat]+self.opened[s]-1,
                     frames=int(self.raw.lengths[s]), reason='fresh match after stop/quota tail boundary')
                for s, (r, seat) in enumerate(self.pairs)
                if self.opened[s] and self.completed[r][seat]+self.opened[s] > counts[r][seat]]


def resume_bundle(args, *, check_owner=True):
    """Hash-bound joint saved state + separate, immutable actual-completion suffix."""
    import psutil
    check_hash(args.resume_receipt, args.resume_receipt_sha)
    check_hash(args.stopped_report, args.stopped_report_sha)
    receipt, report = read_json(args.resume_receipt), read_json(args.stopped_report)
    if (report.get('schema') not in (original.SCHEMA, SCHEMA)
            or report.get('status') not in ('BLOCKED', 'STOPPED', 'PASS_TRAINING')
            or report.get('dll_restored') is not True or not report.get('finished')
            or report.get('seed') != args.seed or report.get('parent_games') != args.parent_games
            or report.get('course_target') != args.target or report.get('roles') != list(ROLES)):
        raise ValueError('Stopped, restored, matching source course required')
    if check_owner:
        try:
            if psutil.Process(report['pid']).create_time() == report['process_created']:
                raise RuntimeError('Previous learner still owns the course')
        except psutil.NoSuchProcess:
            pass
    if (receipt.get('verified') is not True or receipt.get('parent_games') != args.parent_games
            or receipt not in report.get('checkpoints', [])
            or receipt['sha256'] != args.checkpoint_sha
            or Path(receipt['path']).resolve() != args.checkpoint.resolve()):
        raise ValueError('Explicit model does not match a published source receipt')
    for path_key, hash_key in (('path','sha256'), ('ledger','ledger_sha256'), ('rng','rng_sha256')):
        check_hash(receipt[path_key], receipt[hash_key])
    saved = read_json(receipt['ledger'])['games']
    games = report['training_games']
    pair_counts(saved, args.target)
    counts = pair_counts(games, args.target)
    if receipt.get('role_counts') != [sum(c) for c in pair_counts(saved, args.target)]:
        raise ValueError('Receipt role counts differ from its joint ledger')
    if (receipt['completed_games'] != len(saved) or games[:len(saved)] != saved
            or report.get('cumulative_completed') != len(games) or len(games) >= args.target
            or report.get('lineage_completed') != args.parent_games+len(games)):
        raise ValueError('Saved ledger must be an exact prefix of all actual completed games')
    last = report['cycles'][-1] if report.get('cycles') else dict(
        transitions=report['initial_transitions'], updates=report['initial_updates'])
    if report.get('final_transitions') is not None and report.get('final_updates') is not None:
        last = dict(transitions=report['final_transitions'], updates=report['final_updates'])
    lost = {key:int(last[key])-int(receipt[key]) for key in ('updates','transitions')}
    if min(lost.values()) < 0:
        raise ValueError('Stopped counters precede selected joint checkpoint')
    recovery = dict(receipt=str(args.resume_receipt.resolve()), receipt_sha256=args.resume_receipt_sha,
        stopped_report=str(args.stopped_report.resolve()), stopped_report_sha256=args.stopped_report_sha,
        saved_completed=len(saved), charged_completed=len(games), unsaved_completed=len(games)-len(saved),
        unsaved_games=deepcopy(games[len(saved):]), lost_update_epochs=lost['updates'],
        lost_transitions=lost['transitions'], restored_updates=receipt['updates'],
        restored_transitions=receipt['transitions'], pair_counts=counts,
        exact_current_state=False if any(lost.values()) or len(games)>len(saved) else True,
        semantics='restore saved model/Adam/RNG/counters; charge all actual games; discard old native/buffer state')
    return deepcopy(games), report, receipt, recovery


def verify_restored(model, receipt, previous):
    if (model.num_timesteps, model._n_updates) != (receipt['transitions'], receipt['updates']):
        raise ValueError('Loaded model counters differ from joint receipt')
    settings = effective_settings(model)
    if json.loads(json.dumps(settings)) != previous['effective_settings']:
        raise ValueError('Scheduling-only continuation changed effective PPO settings')
    if (settings['grounding_coefficient'], settings['grounding_gradient_ratio']) != (.1, .25):
        raise ValueError('Inherited grounding coefficients differ from approved course')


def publish_checkpoint(model, out, report, boundary, *, verifier=save_verified):
    import torch
    from soku_rl.rl.source_stream import atomic_json
    if boundary not in ('full_update', 'fresh_match_boundary', 'resume_boundary', 'graceful_stop'):
        raise ValueError('Explicit checkpoint boundary required')
    counts = pair_counts(report['training_games'], report['course_target'])
    folder = out/'checkpoints'/f'{len(report["checkpoints"])+1:06d}'
    folder.mkdir(parents=True, exist_ok=False)
    path = folder/'model.zip'
    verifier(model, path)
    atomic_json(folder/'ledger.json', dict(schema=SCHEMA, games=report['training_games'],
        phase=report.get('phase'), recovery=report['recovery'],
        discarded_native=report['discarded_native'], discarded_rollouts=report['discarded_rollouts']))
    torch.save(rng_state(), folder/'rng.pt')
    receipt = dict(schema=SCHEMA, generation=len(report['checkpoints'])+1,
        path=str(path), sha256=digest(path), completed_games=len(report['training_games']),
        role_counts=[sum(c) for c in counts], pair_counts=counts, parent_games=report['parent_games'],
        transitions=model.num_timesteps, updates=model._n_updates, boundary=boundary,
        resume='fresh native matches only; no old LSTM/rollout/Lua state',
        ledger=str(folder/'ledger.json'), ledger_sha256=digest(folder/'ledger.json'),
        rng=str(folder/'rng.pt'), rng_sha256=digest(folder/'rng.pt'), verified=True,
        receipt=str(folder/'receipt.json'), published=time.time())
    atomic_json(folder/'receipt.json', receipt)
    atomic_json(out/'latest-checkpoint.json', receipt)
    report['checkpoints'].append(receipt)
    for threshold in (200, 400, 600, 800):
        if receipt['completed_games'] >= threshold and str(threshold) not in report['milestones']:
            report['milestones'][str(threshold)] = receipt
    atomic_json(out/'report.json', report)
    return receipt


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('checkpoint', 'resume-receipt', 'stopped-report', 'output'):
        p.add_argument('--'+flag, type=Path, required=True)
    for flag in ('checkpoint-sha', 'resume-receipt-sha', 'stopped-report-sha'):
        p.add_argument('--'+flag, required=True)
    p.add_argument('--parent-games', type=int, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--target', type=int, default=800)
    p.add_argument('--lanes', choices=('auto', '4', '8'), default='auto')
    return p


def run(args):
    import sys
    import psutil
    import torch
    from omegaconf import OmegaConf
    from stable_baselines3.common.callbacks import CallbackList
    from stable_baselines3.common.logger import configure
    from event_bc import package, private_game
    import finetune_event_choice as evaluation
    from train_action63 import AuditCallback
    from train_factual_churn_audit import DecisionCount
    from train_factual_history_bc import pin_sources
    from train_pressure_curriculum import NumericAudit
    from train_response_window import zero_state
    from train_style_ppo import parent_reward
    from soku_rl.env import hisouten_env
    from soku_rl.rl.combat_branch_bc import ActualRecurrentHistory
    from soku_rl.rl.factual_history_ppo import FactualHistoryView
    from soku_rl.rl.fast_rollout import fast_runtime
    from soku_rl.rl.ppo import parameter_hash
    from soku_rl.rl.response_window_ppo import ResponseCallback
    from soku_rl.rl.source_stream import atomic_json
    from soku_rl.rl import grounding_targets  # Pin lazy target implementation.

    games, previous, source_receipt, recovery = resume_bundle(args)
    if original.checkpoint_kind(args.checkpoint) != 'grounded':
        raise ValueError('Fixed-seat recovery requires an existing GroundedPPO checkpoint')
    if args.parent_games < 0 or args.seed < 0:
        raise ValueError('Nonnegative explicit parent count and seed required')
    out = args.output.resolve()
    if out.exists() or not out.is_relative_to(STORAGE.resolve()):
        raise ValueError('Fresh P:/SokuRL/runs output required')
    if any((p.info['name'] or '').lower() == 'th123.exe' for p in psutil.process_iter(['name'])):
        raise RuntimeError('Training startup requires released native resources')
    max_lanes = choose_lanes(args.lanes, psutil.virtual_memory().available)
    check_hash(BRIDGE, BRIDGE_SHA)
    reward, binding = parent_reward(REWARD_PARENT)
    if previous['reward_binding'] != binding or previous['environment_sha256'] != digest(ENVIRONMENT):
        raise ValueError('Inherited environment/reward source changed')
    # Compare original imported source pins, not a mutable branch name.
    source_identity = args.stopped_report.parent/'identity.json'
    if not source_identity.is_file():
        raise ValueError('Stopped report must retain its sibling source identity.json')
    for relative, value in read_json(source_identity)['files'].items():
        check_hash(ROOT/relative, value)
    out.mkdir(parents=True)
    report = dict(schema=SCHEMA, status='PREPARING', pid=os.getpid(),
        process_created=psutil.Process().create_time(), started=time.time(), seed=args.seed,
        source_checkpoint=str(args.checkpoint.resolve()), source_sha256=args.checkpoint_sha,
        source_kind='grounded', environment_source=str(ENVIRONMENT), environment_sha256=digest(ENVIRONMENT),
        parent_games=args.parent_games, game_offset=args.parent_games, display_offset=args.parent_games,
        student_games_target=args.target, course_target=args.target, stage_target=args.target,
        training_games=games, cumulative_completed=len(games), lineage_completed=args.parent_games+len(games),
        recovery=recovery, cycles=[], checkpoints=[], milestones={}, roles=list(ROLES), lanes=[],
        evaluation_games=0, bc_updates=0, reward_binding=binding, max_lanes=max_lanes,
        scheduling='fixed role/seat until final pair quota; only quota-tail phase rebuilds',
        parallelism_note='n_steps unchanged; eight lanes double aggregate rollout samples versus four',
        weather='original natural', cards_disabled=True, discarded_native=[], discarded_rollouts=[],
        resets=[], engineering_gate=dict(required_full_updates=2, passed=0), dll_restored=None,
        resume='saved joint state with all actual games charged; fresh matches and empty rollout')
    atomic_json(out/'report.json', report)
    old_reward = hisouten_env.CombatReward
    hisouten_env.CombatReward = reward
    old_env, pins = {}, {}
    model = dll = current_audit = None
    prefix = list(games)
    stop_reason = None

    def set_env(key, value):
        old_env.setdefault(key, os.environ.get(key))
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(value)

    def verify_sources():
        check_hash(args.checkpoint, args.checkpoint_sha)
        check_hash(args.resume_receipt, args.resume_receipt_sha)
        check_hash(args.stopped_report, args.stopped_report_sha)
        check_hash(ENVIRONMENT, report['environment_sha256'])
        check_hash(binding['source'], binding['sha256'])
        check_hash(BRIDGE, BRIDGE_SHA)
        for relative, value in pins.items():
            check_hash(ROOT/relative, value)

    def synchronize():
        if current_audit is not None:
            report['training_games'] = prefix+[dict(row, phase=report['phase']) for row in current_audit.episodes]
        counts = pair_counts(report['training_games'], args.target)
        report.update(cumulative_completed=len(report['training_games']),
            lineage_completed=args.parent_games+len(report['training_games']), pair_completed=counts,
            role_completed={r['name']:sum(c) for r, c in zip(ROLES, counts)})

    def process_snapshot():
        expected = (out/'game/th123.exe').resolve()
        rows = []
        for p in psutil.process_iter(['name', 'exe', 'create_time']):
            if ((p.info['name'] or '').lower() == 'th123.exe' and p.info['exe']
                    and Path(p.info['exe']).resolve() == expected):
                rows.append([p.pid, p.info['create_time']])
        return sorted(rows)

    try:
        for key in ('TEMP', 'TMP', 'TORCH_HOME', 'CUDA_CACHE_PATH', 'MPLCONFIGDIR'):
            folder = out/key; folder.mkdir(); set_env(key, folder)
        torch.set_num_threads(1)
        model = load_model(args.checkpoint, seed=args.seed)
        if not model.policy.optimizer.state:
            raise ValueError('Full saved Adam required')
        verify_restored(model, source_receipt, previous)
        restore_rng(torch.load(source_receipt['rng'], map_location='cpu', weights_only=False))
        report['effective_settings'] = effective_settings(model)
        report.update(initial_transitions=model.num_timesteps, initial_updates=model._n_updates)
        pins = pin_sources(out)
        plan = ROOT/'rl/config/id_grounded_ppo.json'
        pins[plan.relative_to(ROOT).as_posix()] = digest(plan)
        target_plan = out/'code/rl/config/id_grounded_ppo.json'
        target_plan.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(plan, target_plan)
        identity = read_json(out/'identity.json'); identity['files'] = pins
        atomic_json(out/'identity.json', identity)
        cfg = OmegaConf.to_container(OmegaConf.load(ENVIRONMENT), resolve=True)
        cfg['output'] = str(out)
        cfg['runtime'].update(game_directory=str(out/'game'), fixed_weather=None,
            cards_disabled=True, fresh_reset=True, record_replays=False,
            command=[sys.executable, '-B', str(ROOT/'rl/tools/rollout_worker.py')])
        cfg['episode']['max_frames'] = 7200
        cfg['action63']['dagger']['enabled'] = False
        cfg['action63']['attack_entry_reward'] = None
        cfg['action63']['command_feedback_diagnostic'] = False
        OmegaConf.save(OmegaConf.create(cfg), out/'environment.yaml')
        current = Path(publish_checkpoint(model, out, report, 'resume_boundary')['path'])
        scripts = package(ENVIRONMENT)
        private_game(TEMPLATE, out/'game', bridge=BRIDGE)
        dll = out/'game/modules/SokuRLBridge/SokuRLBridge.dll'
        check_hash(dll, BRIDGE_SHA)
        for key, value in dict(SOKURL_GAME_DIR=out/'game', SOKURL_ANIMATION_PLAYERS_ONLY='1',
                SOKURL_COMPACT_OBSERVATION='0', SOKURL_COMBAT_PROVENANCE_V10='1',
                SOKURL_WEATHER_HP_AUDIT='1', SOKURL_WEATHER_LOG_ROOT=out/'weather-records').items():
            set_env(key, value)
        for key in ('SOKURL_FAST_RESET_PROVIDER', 'SOKURL_ISOLATED_GAME_ROOT'):
            set_env(key, None)
        numeric = NumericAudit(out)
        last_checkpoint_count = len(games)
        with fast_runtime() as fast_counts:
            phase = 0
            pairs = ()
            while active_pairs(report['training_games'], args.target, max_lanes):
                if (out/'STOP').exists():
                    stop_reason = 'Explicit STOP requested'; break
                verify_sources()
                pairs = active_pairs(report['training_games'], args.target, max_lanes, pairs)
                lanes = len(pairs)
                folder = out/f'phase-{phase}'; folder.mkdir()
                report.update(phase=phase, active_lanes=lanes)
                prefix = list(report['training_games'])
                current_audit = None
                phase_rng = rng_state()
                with evaluation.native_view(cfg, folder, 'student', args.seed+phase, lanes, scripts) as (raw, base, backend):
                    starts = FixedSeatStarts(raw, scripts, prefix, args.target, args.seed,
                        max_lanes=max_lanes, process_snapshot=process_snapshot, pairs=pairs)
                    view = FactualHistoryView(base)
                    model = load_model(current, env=view, seed=args.seed)
                    zero_state(model, lanes)
                    model.set_logger(configure(str(folder/'scalars'), ['csv']))
                    response = ResponseCallback(base, narrow_stun=True, apply_response_filter=False)
                    history = ActualRecurrentHistory()

                    class QuotaAudit(AuditCallback):
                        def _on_step(self):
                            result = super()._on_step()
                            synchronize()
                            report['lanes'] = starts.snapshot()
                            report['phase_resets'] = starts.reset_metrics
                            if any('episode' in info for info in self.locals['infos']):
                                atomic_json(out/'report.json', report)
                            return result and not starts.stop_after_step

                    current_audit = QuotaAudit(folder)
                    callbacks = CallbackList([history, response, DecisionCount(response), current_audit, numeric])
                    restore_rng(phase_rng)
                    report.update(status='TRAINING', runtime_identity=backend.identity)
                    atomic_json(out/'report.json', report)
                    try:
                        while not starts.stop_after_step:
                            if (out/'STOP').exists():
                                stop_reason = 'Explicit STOP requested'; break
                            if psutil.virtual_memory().available < 2*GIB:
                                stop_reason = 'Available memory below2GiB reserve'; break
                            if len(report['cycles']) >= 100000:
                                stop_reason = 'Finite rollout safety cap'; break
                            before, updates = parameter_hash(model.policy), model._n_updates
                            begun, cpu = time.perf_counter(), time.process_time()
                            with measure_update(model) as update:
                                model.learn(model.n_steps*lanes, callback=callbacks,
                                            reset_num_timesteps=False, log_interval=None)
                            elapsed, cpu_elapsed = time.perf_counter()-begun, time.process_time()-cpu
                            full = model.rollout_buffer.full
                            synchronize()
                            if full:
                                shape = tuple(model.rollout_buffer.rewards.shape)
                                if shape != (model.n_steps, lanes) or model.rollout_buffer.durations.shape != shape:
                                    raise RuntimeError('Native rollout lane/duration shape mismatch')
                                processes = native_processes(out/'game', lanes)
                                if parameter_hash(model.policy) == before or model._n_updates <= updates:
                                    raise RuntimeError('Full PPO rollout failed to update')
                                metrics = {k:float(v) for k,v in model.logger.name_to_value.items()
                                           if k.startswith('train/') and isinstance(v,(int,float,np.number))}
                                for key in ('train/grounding_loss','train/grounding_auxiliary_grad','train/grounding_valid_fraction'):
                                    if not math.isfinite(metrics.get(key, float('nan'))) or metrics[key] <= 0:
                                        raise RuntimeError('Invalid grounding gate: '+key)
                                begun_refresh = time.perf_counter(); history.refresh(model)
                                refresh_seconds = time.perf_counter()-begun_refresh
                            else:
                                metrics, refresh_seconds, processes = {}, 0., []
                                if parameter_hash(model.policy) != before or model._n_updates != updates:
                                    raise RuntimeError('Quota partial rollout updated parameters')
                                report['discarded_rollouts'].append(dict(phase=phase,
                                    decisions=int(model.rollout_buffer.pos), lanes=lanes,
                                    reason='final pair quota; all completed games charged'))
                            count = len(report['training_games'])
                            report['cycles'].append(dict(games=count, transitions=model.num_timesteps,
                                updates=model._n_updates, full_rollout=full, seconds=elapsed,
                                cpu_seconds=cpu_elapsed, update_seconds=update['seconds'],
                                update_cpu_seconds=update['cpu_seconds'], rollout_shape=[model.n_steps, lanes],
                                active_lanes=lanes, native_processes=processes,
                                rollout_and_learn_overhead_seconds=max(0.,elapsed-update['seconds']),
                                history_refresh_seconds=refresh_seconds, scalars=metrics,
                                rss_bytes=psutil.Process().memory_info().rss,
                                available_bytes=psutil.virtual_memory().available,
                                numerics=numeric.records[-1] if full else None))
                            model.logger.record('time/total_timesteps', model.num_timesteps)
                            model.logger.dump(model.num_timesteps)
                            gate = full and report['engineering_gate']['passed'] < 2
                            crossing = any(count >= t and str(t) not in report['milestones'] for t in (200,400,600,800))
                            if gate or (full and (count-last_checkpoint_count >= 20 or crossing)):
                                verify_sources()
                                publish_checkpoint(model, out, report, 'full_update')
                                last_checkpoint_count = count
                                if gate:
                                    report['engineering_gate']['passed'] += 1
                            report.update(effective_settings=effective_settings(model), lanes=starts.snapshot(),
                                          phase_resets=starts.reset_metrics)
                            atomic_json(out/'report.json', report)
                            atomic_json(out/'progress.json', dict(status='TRAINING', cumulative_completed=count,
                                transitions=model.num_timesteps, updates=model._n_updates, phase=phase,
                                lanes=report['lanes'], at=time.time()))
                    finally:
                        synchronize()
                        report['discarded_native'].extend(starts.discarded(report['training_games']))
                        report['resets'].extend(dict(row, phase=phase) for row in starts.reset_metrics)
                check_hash(dll, BRIDGE_SHA)
                verify_sources()
                current = Path(publish_checkpoint(model, out, report,
                    'graceful_stop' if stop_reason else 'fresh_match_boundary')['path'])
                last_checkpoint_count = len(report['training_games'])
                current_audit = None
                phase += 1
                if stop_reason:
                    break
            report['fast_runtime'] = fast_counts
        synchronize()
        verify_sources()
        if not stop_reason:
            if pair_counts(report['training_games'], args.target) != [[args.target//8]*2 for _ in ROLES]:
                raise RuntimeError('Exact completed role/seat quotas not reached')
            if report['engineering_gate']['passed'] < 2:
                raise RuntimeError('No two full verified grounding updates')
        last = report['checkpoints'][-1]
        shutil.copyfile(last['path'], out/'final.zip')
        check_hash(out/'final.zip', last['sha256'])
        report.update(status='STOPPED' if stop_reason else 'PASS_TRAINING', stop_reason=stop_reason,
            final_sha256=last['sha256'], final_checkpoint_receipt=last['receipt'], finished=time.time())
    except BaseException:
        synchronize()
        report.update(status='BLOCKED', error=traceback.format_exc(), finished=time.time())
        raise
    finally:
        hisouten_env.CombatReward = old_reward
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        if dll is not None:
            try:
                report['dll_restored'] = digest(dll) == BRIDGE_SHA
            except OSError:
                report['dll_restored'] = False
        report['elapsed_seconds'] = time.time()-report['started']
        report['final_transitions'] = model.num_timesteps if model is not None else None
        report['final_updates'] = model._n_updates if model is not None else None
        atomic_json(out/'report.json', report)
        atomic_json(out/'progress.json', dict(status=report['status'],
            cumulative_completed=len(report['training_games']), transitions=report['final_transitions'],
            updates=report['final_updates'], phase=report.get('phase', 0), at=time.time()))


if __name__ == '__main__':
    run(parser().parse_args())
