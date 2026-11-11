"""Four fixed-lane BO3 card PPO. Pilot8/320F or explicitly selected100/7200F.

Launch only after resource coordination. Imports have no native side effects.
"""
import argparse
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV = Path('P:/SokuRL/runs/curriculum3100-3500-20261109/cirno100-second/environment.yaml')
SETTINGS = dict(learning_rate=3e-5, n_steps=256, batch_size=256, n_epochs=4,
               gamma=1., gae_lambda=.99, ent_coef=.01, clip_range=.2)
LFO_LEARNING_RATE = 1e-3
SCHEMA = 'bo3_cards_ppo_v1'
MIN_AVAILABLE_BYTES = 2 * 2**30
ONEDNN_CACHE_CAPACITY = 8
LEGACY_LOW_MEMORY_ERROR = 'RuntimeError: Native runtime memory reserve fell below2GiB'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(path, expected):
    if sha(path) != expected:
        raise ValueError('SHA256 mismatch: '+str(path))


def memory_footprint(psutil, lane_processes, *, background=False):
    def process_bytes(pid):
        try:
            info = psutil.Process(pid).memory_info()
        except psutil.Error:
            return dict(pid=pid, rss_bytes=None, private_bytes=None)
        return dict(pid=pid, rss_bytes=info.rss, private_bytes=getattr(info, 'private', None))

    learner = os.getpid()
    snapshot = dict(learner=process_bytes(learner), games=[dict(slot=slot, **process_bytes(process.pid))
                    for slot, process in sorted(lane_processes.items())])
    if background:
        owned = {learner, *(p.pid for p in lane_processes.values())}
        groups = {}
        for process in psutil.process_iter(['pid', 'name', 'memory_info']):
            pid, name, info = (process.info[key] for key in ('pid', 'name', 'memory_info'))
            if pid in owned or name is None or info is None:
                continue
            row = groups.setdefault(name, dict(name=name, processes=0, rss_bytes=0, private_bytes=0))
            row['processes'] += 1
            row['rss_bytes'] += info.rss
            row['private_bytes'] += getattr(info, 'private', 0)
        snapshot['largest_other_executables_by_rss'] = sorted(groups.values(),
            key=lambda row: row['rss_bytes'], reverse=True)[:8]
    return snapshot


def budget(args):
    if args.mode == 'pilot':
        return (16 if getattr(args, 'serial_tasks', False) else 8), 320
    if args.mode == 'train':
        if not (getattr(args, 'ppo_only_control', False) or getattr(args, 'lfo_manifest', None)):
            raise ValueError('Specify a calibrated LfO manifest or explicitly select --ppo-only-control.')
        target = getattr(args, 'max_round', 100)
        if target not in (100, 800):
            raise ValueError('max-round must be100 or800 complete BO3 matches')
        return target, 7200
    raise ValueError('Explicit pilot/train mode required')


def phase_plan(target, *, serial, pilot=False):
    """Exact completed-match quotas. Extras balance both role/seats and slots."""
    from soku_rl.rl.bo3_training_env import LANES
    if not serial:
        return [dict(index=0, role='mixed', lanes=LANES, quotas=[target//4]*4, target=target)]
    size = 8 if pilot else min(target//4, 400)
    if size < 4:
        raise ValueError('A serial phase must start four nonempty lanes')
    result, remaining, extra_cursor = [], target, 0
    extra_order = (0, 2, 1, 3)
    while remaining:
        count = min(size, remaining)
        quotas = [count//4]*4
        for _ in range(count % 4):
            quotas[extra_order[extra_cursor % 4]] += 1
            extra_cursor += 1
        role = ('MarisaGod', 'MarisaPassive')[len(result) % 2]
        result.append(dict(index=len(result), role=role, target=count, quotas=quotas,
                           lanes=tuple((role, seat) for seat in (0,1,0,1))))
        remaining -= count
    return result


def resume_prefix(args, plans):
    path = getattr(args, 'resume_report', None)
    if path is None:
        return None
    if args.mode != 'train' or not args.serial_tasks or args.source_kind != 'card65':
        raise ValueError('Report resume requires serial card65 training')
    previous = json.loads(path.read_text(encoding='utf-8'))
    stopped = previous.get('status') == 'STOPPED'
    memory_failure = (previous.get('status') == 'FAILED'
                      and previous.get('error', '').rstrip().endswith(LEGACY_LOW_MEMORY_ERROR))
    if (previous.get('schema') != SCHEMA or not (stopped or memory_failure)
            or previous.get('seed') != args.seed or not previous.get('serial_tasks')
            or previous.get('max_round') != args.max_round or previous.get('native_closed') is not True
            or previous.get('dll_restored') is not True):
        raise ValueError('Expected a verified stopped or low-memory run with the same seed and schedule')
    receipt = previous['checkpoints'][-1]
    if (Path(receipt['path']).resolve() != args.checkpoint.resolve() or
            receipt['sha256'] != args.checkpoint_sha or
            (stopped and receipt['boundary'] != 'final_fresh_match_resume_only')):
        raise ValueError('Resume source must be the last published checkpoint')
    ledger, rng = Path(receipt['ledger']), Path(receipt['rng'])
    check(ledger, receipt['ledger_sha256'])
    check(rng, receipt['rng_sha256'])
    games = json.loads(ledger.read_text(encoding='utf-8'))
    reported = previous['training_games']
    if (len(games) != receipt['completed_games'] or len(games) >= args.max_round
            or games != reported[:len(games)] or (stopped and len(games) != len(reported))):
        raise ValueError('Saved ledger and reported match prefix differ')
    phase_index = 0
    counts_by_phase = [[0]*4 for _ in plans]
    for index, row in enumerate(games, 1):
        plan = plans[phase_index]
        counts = counts_by_phase[phase_index]
        slot = row['lane_id']
        if slot not in range(4) or counts[slot] >= plan['quotas'][slot]:
            raise ValueError('Saved match exceeds its lane quota')
        role, seat = plan['lanes'][slot]
        if (row['index'], row['phase'], row['role'], row['learner_seat'],
                row['context']['match_ordinal']) != (index, phase_index, role, seat, counts[slot]):
            raise ValueError('Saved match order, role, seat or seed ordinal differs from the schedule')
        counts[slot] += 1
        if counts == plan['quotas']:
            phase_index += 1
    return dict(report=str(path.resolve()), games=games, counts_by_phase=counts_by_phase,
                phase_index=phase_index, receipt=receipt, reported_completed=len(reported),
                reported_updates=previous['updates'],
                parent_games=previous['parent_games'])


def rebind_rollout(model, view, history, *, retained=None):
    """Change only live sampling state; retain the very same policy and Adam."""
    import torch
    from sb3_contrib.common.recurrent.type_aliases import RNNStates
    from audit_bo3_lfo_update import state_sha
    before = dict(policy=state_sha(model.policy.state_dict()),
                  adam=state_sha(model.policy.optimizer.state_dict()),
                  transitions=model.num_timesteps, updates=model._n_updates)
    policy, optimizer = model.policy, model.policy.optimizer
    model.n_envs = view.num_envs
    model.set_env(view, force_reset=True)
    model.rollout_buffer = type(model.rollout_buffer)(model.n_steps, model.observation_space,
        model.action_space, (model.n_steps,1,view.num_envs,256), model.device,
        gamma=model.gamma, gae_lambda=model.gae_lambda, n_envs=view.num_envs)
    zero = tuple(torch.zeros(1,view.num_envs,256,device=model.device) for _ in range(2))
    model._last_lstm_states = RNNStates(zero, tuple(x.clone() for x in zero))
    if retained is None:
        model._last_obs = None
        model._last_episode_starts = np.ones(view.num_envs, bool)
        history.histories = [[] for _ in range(view.num_envs)]
    else:
        model._last_obs, model._last_episode_starts = retained
        history.refresh(model)
    after = dict(policy=state_sha(model.policy.state_dict()),
                 adam=state_sha(model.policy.optimizer.state_dict()),
                 transitions=model.num_timesteps, updates=model._n_updates)
    if before != after or model.policy is not policy or model.policy.optimizer is not optimizer:
        raise RuntimeError('Environment transition changed policy/Adam/counters')
    return dict(**after, same_policy_object=True, same_optimizer_object=True,
                state_exact=True, lanes=view.num_envs, fresh_matches=retained is None)


def initialize_lfo_state(model, manifest_sha):
    old = getattr(model, 'bo3_lfo_state', None)
    if old and old.get('manifest_sha256') != manifest_sha:
        raise ValueError('Continuation LfO manifest identity differs from checkpoint')
    initial = old.get('updates', 0) if old else 0
    if type(initial) is not int or initial < 0:
        raise ValueError('Invalid saved LfO update counter')
    model.bo3_lfo_state = dict(old or {}, manifest_sha256=manifest_sha, updates=initial)
    return initial


def effective_settings(model):
    return dict(**{k:getattr(model,k) for k in ('n_steps','batch_size','n_epochs','gamma',
        'gae_lambda','ent_coef','vf_coef','max_grad_norm','normalize_advantage','target_kl')},
        learning_rate=model.lr_schedule(1.), clip_range=model.clip_range(1.),
        optimizer_groups=[{k:v for k,v in g.items() if k in ('group_name','lr','eps','betas')}
                          for g in model.policy.optimizer.param_groups],
        actions=int(model.action_space.n), observation_width=int(model.observation_space.shape[0]),
        actor_lstm_hidden=model.policy.lstm_actor.hidden_size,
        critic_lstm_hidden=model.policy.lstm_critic.hidden_size)


def run(args):
    target, limit = budget(args)
    serial = getattr(args, 'serial_tasks', False)
    plans = phase_plan(target, serial=serial, pilot=args.mode == 'pilot')
    prefix = resume_prefix(args, plans)
    phase_index = prefix['phase_index'] if prefix else 0
    lfo_manifest = getattr(args, 'lfo_manifest', None)
    lfo_sha = getattr(args, 'lfo_sha', None)
    if bool(lfo_manifest) != bool(lfo_sha) or (lfo_manifest and args.ppo_only_control):
        raise ValueError('LfO manifest and SHA must be paired and cannot be used for a PPO-only control')
    lfo_batch = None
    if lfo_manifest:
        from soku_rl.rl.bo3_lfo_dataset import load_lfo_dataset
        from soku_rl.rl.bo3_lfo_update import update_card_actor
        lfo_batch, lfo_evidence = load_lfo_dataset(lfo_manifest, lfo_sha, formal=args.mode == 'train')
    import torch
    import psutil
    from omegaconf import OmegaConf
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList
    from stable_baselines3.common.logger import configure
    from event_bc import private_game, package
    from game_runtime.startup import configure_game
    from soku_rl.env.hisouten_env import EpisodeConfig
    from soku_rl.env.wrappers.learning import LearningConfig, LearningInterface
    from soku_rl.rl.bo3_training_env import native_batch, BO3World, BO3Vec, LANES, retire_lanes
    from soku_rl.rl.cross_teaching import OriginalGodPolicy
    from soku_rl.rl.passive_opponents import PassiveOpponent
    from soku_rl.rl.factual65_policy import CardFactualPPO, CardFactualPolicy, Action65View
    from soku_rl.rl.factual_history_ppo import FactualHistoryView
    from soku_rl.rl.card_checkpoint import initialize_card_ppo, initialize_card_from_ppo
    from soku_rl.rl.card_use_accounting import CardUseAccounting
    from soku_rl.rl.frame_decisions import NativeDurationCallback
    from soku_rl.rl.combat_branch_bc import ActualRecurrentHistory
    from soku_rl.rl.fast_rollout import fast_runtime
    from soku_rl.rl.source_stream import atomic_json
    from soku_rl.rl.ppo import parameter_hash
    from train_grounded_ppo import save_verified, measure_update, rng_state, preserve_rng, restore_rng
    from train_factual_history_bc import pin_sources
    from audit_bo3_lfo_update import state_sha  # Pin the exact transition verifier before learning.

    out = args.output.resolve()
    game = args.prepared_game.resolve() if args.prepared_game else out/'game'
    if out.exists() or not out.is_relative_to(Path('P:/SokuRL/runs').resolve()):
        raise ValueError('Fresh P:/SokuRL/runs output required')
    check(args.checkpoint, args.checkpoint_sha)
    check(args.bridge, args.bridge_sha)
    if any((p.info['name'] or '').lower() == 'th123.exe' for p in psutil.process_iter(['name'])):
        raise RuntimeError('Coordinate existing native owners before four-lane launch')
    starting_memory = psutil.virtual_memory().available
    if starting_memory < 2 * MIN_AVAILABLE_BYTES:
        raise RuntimeError(f'Four-lane admission requires 4 GiB available, found {starting_memory / 2**30:.2f} GiB')
    out.mkdir(parents=True)
    report = dict(schema=SCHEMA, status='PREPARING', mode=args.mode, pid=os.getpid(),
        experiment=('observation_card_lfo' if lfo_batch else
                    'ppo_only_control' if args.mode == 'train' else 'ppo_engineering_pilot'),
        process_created=psutil.Process().create_time(), started=time.time(), seed=args.seed,
        source_kind=args.source_kind, source_checkpoint=str(args.checkpoint.resolve()),
        source_sha256=args.checkpoint_sha, bridge=str(args.bridge.resolve()), bridge_sha256=args.bridge_sha,
        training_games=[], student_games_target=target, course_target=target, cumulative_completed=0,
        parent_games=1600 if args.source_kind == 'ppo1600' else 0, display_offset=0, game_offset=0,
        round_limit_frames=limit, short_round_engineering_only=args.mode == 'pilot',
        weather='clear', cards_disabled=False, compact_observations=args.compact_observations,
        reward=dict(signed_net_hp_scale=10000,
            timeout_round=-1, match_win=1, match_loss=-1, synthetic_hp_and_refill_excluded=True),
        lfo=dict(status='disabled_pending_inverse_calibration', updates=0), bc_updates=0,
        cycles=[], checkpoints=[], discarded_rollouts=[], resets=[], lanes=[],
        dll_restored=None, engineering_gate=dict(full_updates=0, same_pid_resets=0))
    report.update(serial_tasks=serial, max_round=target, phases=[dict(p, status='PENDING',
        completed=0, full_updates=0) for p in plans], phase_index=phase_index, optimizer_transitions=[],
        memory=dict(starting_available_bytes=starting_memory, reserve_bytes=MIN_AVAILABLE_BYTES,
                    onednn_primitive_cache_capacity=os.environ.get('ONEDNN_PRIMITIVE_CACHE_CAPACITY')))
    if prefix:
        report['parent_games'] = prefix['parent_games']
        report['resume'] = dict(source_report=prefix['report'], completed=len(prefix['games']),
                                reported_completed=prefix['reported_completed'],
                                reported_updates=prefix['reported_updates'],
                                lane_counts=prefix['counts_by_phase'][phase_index], fresh_matches=True)
    if lfo_batch:
        report['lfo'] = dict(status='active', updates=0, manifest=str(lfo_manifest.resolve()),
                             manifest_sha256=lfo_sha, calibration=lfo_evidence,
                             learning_rate=LFO_LEARNING_RATE, optimizer='stateless_card_head_sgd')
    atomic_json(out/'report.json', report)
    cfg = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    episode = EpisodeConfig.from_dict(cfg['episode'])
    episode = replace(episode, max_frames=3*limit+10000, combat_reward=None)
    learning = LearningConfig(**cfg['wrappers'])
    if learning.action_set != 'combat':
        raise ValueError('Existing combat primitive interface required')
    learning = replace(learning, health_potential_scale=0.)
    interface = LearningInterface(episode, learning)
    scripts = package(args.config)
    cfg['episode'] = {**cfg['episode'], 'max_frames':episode.max_frames, 'combat_reward':None}
    cfg['runtime'].update(game_directory=str(game), fixed_weather='clear',
                          fresh_reset=True, cards_disabled=False)
    cfg['wrappers']['health_potential_scale'] = 0.
    OmegaConf.save(OmegaConf.create(cfg), out/'environment.yaml')
    model = world = batch = raw = base = view = history = None
    old_env = {}
    pins = {}
    card_books = {}
    saved_count = -1
    completed_games, previous_resets, previous_forfeits = [], [], []
    completed_counts = [0]*4
    if prefix:
        completed_games = [row for row in prefix['games'] if row['phase'] < phase_index]
        for i, counts in enumerate(prefix['counts_by_phase'][:phase_index]):
            report['phases'][i].update(status='COMPLETE', completed=sum(counts))
            completed_counts = [a+b for a,b in zip(completed_counts, counts)]

    def env(key, value):
        old_env.setdefault(key, os.environ.get(key))
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(value)

    def sync():
        if world is not None:
            report['training_games'] = completed_games + world.games
            report['cumulative_completed'] = len(report['training_games'])
            report['lane_completed'] = [a+b for a,b in zip(completed_counts,world.counts)]
            report['resets'] = previous_resets + world.resets
            report['forfeits'] = previous_forfeits + [dict(x, phase=phase_index) for x in batch.forfeits]
            report['phases'][phase_index]['completed'] = len(world.games)
            report['engineering_gate']['same_pid_resets'] = sum(r['same_pid'] is True for r in report['resets'])
            report['lanes'] = [dict(slot=s, role=world.lanes[s][0], learner_seat=world.lanes[s][1],
                current=1, character=1, profile=world.lanes[s][0], completed=world.counts[s],
                quota=world.quotas[s], phase=phase_index,
                pid=batch.processes[s].pid if s in batch.processes else None) for s in range(4)]
        if model is not None:
            report['effective_settings'] = effective_settings(model)
            report['updates'] = model._n_updates
            report['transitions'] = model.num_timesteps

    last_memory_sample = None

    def record_memory(stage, available, *, pressure=False, force=False):
        nonlocal last_memory_sample
        now = time.monotonic()
        if last_memory_sample is not None and not (pressure or force) and now-last_memory_sample < 60:
            return
        first_sample = last_memory_sample is None
        last_memory_sample = now
        sample = dict(time=time.time(), stage=stage, available_bytes=available,
                      completed_games=report['cumulative_completed'])
        sample.update(memory_footprint(psutil, batch.processes if batch else {},
                                       background=first_sample or pressure))
        if pressure:
            report['memory']['stop_sample'] = sample
        try:
            with (out/'memory.jsonl').open('a', encoding='utf-8') as file:
                file.write(json.dumps(sample) + '\n')
        except OSError as error:
            report['memory']['telemetry_write_error'] = str(error)

    def memory_pressure(stage):
        if report.get('stop_reason') == 'memory_pressure':
            return True
        available = psutil.virtual_memory().available
        pressure = available < MIN_AVAILABLE_BYTES
        if pressure:
            report['memory'].update(available_at_stop_bytes=available, stage=stage)
            report['stop_reason'] = 'memory_pressure'
        record_memory(stage, available, pressure=pressure)
        return pressure

    def record_unfinished_matches():
        report['unfinished_matches'] = [dict(slot=s, frame=world.episodes[s].frame,
            context=world.context.get(s)) for s in batch.processes if not world.episodes[s].ended]

    def publish(boundary):
        nonlocal saved_count
        sync()
        number = len(report['checkpoints'])
        folder = out/'checkpoints'/f'{number:04d}'
        folder.mkdir(parents=True)
        pending = folder/'pending.zip'
        save_verified(model, pending, model_class=CardFactualPPO)
        final = folder/'model.zip'
        os.replace(pending, final)
        ledger = folder/'ledger.json'
        atomic_json(ledger, report['training_games'])
        state = folder/'rng.pt'
        torch.save(rng_state(), state)
        receipt = dict(path=str(final), sha256=sha(final), completed_games=len(report['training_games']),
            updates=model._n_updates, transitions=model.num_timesteps, boundary=boundary,
            ledger=str(ledger), ledger_sha256=sha(ledger), rng=str(state), rng_sha256=sha(state),
            native_resume='fresh matches only; live states and partial buffer not checkpointed')
        atomic_json(folder/'receipt.json', receipt)
        report['checkpoints'].append(receipt)
        saved_count = len(report['training_games'])
        atomic_json(out/'report.json', report)
        return final

    def frame_hook(slot, native, timestep, step):
        if int(native.frameId) == 0:
            card_books[slot] = CardUseAccounting(world.lanes[slot][1], int(native.segmentId))
        data = timestep.diagnostics
        card_books[slot].observe(int(native.frameId), data['shared_native_context'][0].players,
            events=data.get('native_combat_events'), complete='native_combat_events' in data)
        if step.terminated:
            world.card_counts[slot] = card_books[slot].summary()

    def make_phase():
        nonlocal batch, world, raw, base, view
        plan = plans[phase_index]
        batch = native_batch(limit, frame_hook=frame_hook, lanes=plan['lanes'],
                             compact_observations=args.compact_observations)
        batch.fresh_reset, batch.cards_disabled, batch.fixed_weather = True, False, 'clear'
        batch.configure_observation(episode.backend_observation())
        world = BO3World(batch, episode, interface, dict(
            MarisaGod=OriginalGodPolicy(scripts,'01_marisa_main.ai'),
            MarisaPassive=PassiveOpponent('evasive_keepaway')), args.seed, plan['quotas'],
            lanes=plan['lanes'], phase=phase_index, game_offset=len(completed_games))
        if prefix and phase_index == prefix['phase_index']:
            world.games.extend(row for row in prefix['games'] if row['phase'] == phase_index)
            world.counts[:] = prefix['counts_by_phase'][phase_index]
        raw = BO3Vec(world, slots=[slot for slot, count in enumerate(world.counts)
                                  if count < world.quotas[slot]])
        base = Action65View(raw, interface, scripts)
        view = FactualHistoryView(base)
        card_books.clear()
        report['phase_index'] = phase_index
        report['phases'][phase_index]['status'] = 'ACTIVE'

    try:
        torch.set_num_threads(1)
        record_memory('before_native_start', psutil.virtual_memory().available)
        for key in ('TEMP', 'TMP', 'TORCH_HOME', 'CUDA_CACHE_PATH', 'MPLCONFIGDIR'):
            folder = out/key; folder.mkdir(); env(key, folder)
        for key, value in dict(SOKURL_GAME_DIR=game, SOKURL_TRAINING_BO3='1', SOKURL_FRESH_RESET='1',
            SOKURL_HUMAN_MATCH='0', SOKURL_NATIVE_INPUT_COUNTERS='1', SOKURL_IDLE_WAIT='1',
            SOKURL_MUTE_AUDIO='1', SOKURL_COMBAT_EVENTS='1', SOKURL_COMBAT_PROVENANCE_V10='1',
            SOKURL_ANIMATION_PLAYERS_ONLY='1', SOKURL_COMPACT_FAST='0',
            SOKURL_COMPACT_OBSERVATION='32' if args.compact_observations else '0',
            SOKURL_WEATHER_HP_AUDIT='1').items():
            env(key, value)
        for key in ('SOKURL_FAST_RESET_PROVIDER','SOKURL_FIXED_WEATHER',
                    'SOKURL_ISOLATED_GAME_ROOT'):
            env(key, None)
        if args.prepared_game:
            from bo3_native_smoke import reopen_private_game
            check(game/'modules/SokuRLBridge/SokuRLBridge.dll', args.bridge_sha)
            if not game.is_relative_to(Path('P:/SokuRL').resolve()):
                raise ValueError('Prepared private game must be on P')
            reopen_private_game(game, out)
        else:
            private_game(ROOT/'rl/runs/post-reboot-startup-20261101/game', game, bridge=args.bridge)
        configure_game(str(game))
        make_phase()
        if args.source_kind == 'card65':
            model = CardFactualPPO.load(args.checkpoint, env=view, device='cpu')
            receipt = dict(source=str(args.checkpoint), source_sha256=args.checkpoint_sha,
                           mode='explicit_card65_checkpoint', original=getattr(model,'card_initialization',None))
            if prefix:
                source = prefix['receipt']
                if (model._n_updates, model.num_timesteps) != (source['updates'], source['transitions']):
                    raise ValueError('Resume optimizer counters differ from receipt')
                restore_rng(torch.load(source['rng'], map_location='cpu', weights_only=False))
        else:
            initialize = initialize_card_from_ppo if args.source_kind == 'ppo1600' else initialize_card_ppo
            model, receipt = initialize(args.checkpoint, view, SETTINGS, args.seed, device='cpu')
        for key, value in SETTINGS.items():
            actual = getattr(model, key)
            if callable(actual):actual = actual(1.)
            if actual != value:raise ValueError('Unexpected PPO setting: '+key)
        report['initialization'] = receipt
        if lfo_batch:
            initial_lfo_updates = initialize_lfo_state(model, lfo_sha)
            report['lfo'].update(initial_updates=initial_lfo_updates, cumulative_updates=initial_lfo_updates)
        report['initial_updates'] = model._n_updates
        report['initial_transitions'] = model.num_timesteps
        atomic_json(out/'initialization.json', receipt)
        pins = pin_sources(out)
        model.set_logger(configure(str(out/'scalars'), ['csv']))
        history = ActualRecurrentHistory(replay_episode_state=CardFactualPolicy.replay_episode_state)

        class Audit(BaseCallback):
            def _on_step(self):
                self.last_obs = self.locals['new_obs'].copy()
                self.last_dones = self.locals['dones'].copy()
                for action, info in zip(self.locals['actions'], self.locals['infos']):
                    if int(action) != info['decision_action'] or info['actor_source'] != 'student':
                        raise RuntimeError('On-policy action provenance mismatch')
                if any('episode' in i for i in self.locals['infos']):
                    sync()
                    atomic_json(out/'report.json', report)
                if self.n_calls % 32 == 0 and memory_pressure('rollout'):
                    return False
                return not raw.retire and not (out/'STOP').exists()

        audit = Audit()
        callbacks = CallbackList([history, NativeDurationCallback(), audit])
        publish('initialized_offline')
        record_memory('before_first_rollout', psutil.virtual_memory().available, force=True)
        with fast_runtime() as fast_counts:
            report['status'] = 'TRAINING'
            for cycle in range(args.max_cycles):
                check(args.bridge, args.bridge_sha)
                if (out/'STOP').exists():
                    report['status'] = 'STOPPED'; break
                if memory_pressure('before_rollout'):
                    report['status'] = 'STOPPED'; break
                before = parameter_hash(model.policy)
                updates = model._n_updates
                start, cpu = time.perf_counter(), time.process_time()
                with measure_update(model) as timing:
                    model.learn(model.n_steps*view.num_envs, callback=callbacks,
                                reset_num_timesteps=False, log_interval=None)
                full = bool(model.rollout_buffer.full)
                sync()
                scalars = {k:float(v) for k,v in model.logger.name_to_value.items()
                           if k.startswith('train/') and isinstance(v,(float,int,np.number))}
                lfo_metrics = None
                history_seconds = 0.0
                if full:
                    if model._n_updates <= updates or parameter_hash(model.policy) == before:
                        raise RuntimeError('Full rollout did not update PPO')
                    if not all(np.isfinite(v) for v in scalars.values()):
                        raise RuntimeError('Nonfinite PPO metric')
                    if not all(torch.isfinite(p).all() for p in model.policy.parameters()):
                        raise RuntimeError('Nonfinite model parameter')
                    if lfo_batch:
                        lfo_metrics = update_card_actor(model.policy, lfo_batch, learning_rate=LFO_LEARNING_RATE)
                        if lfo_metrics['after_nll'] >= lfo_metrics['before_nll']:
                            raise RuntimeError('LfO did not improve its accepted card target NLL')
                        report['lfo']['updates'] += 1
                        report['lfo']['cumulative_updates'] = initial_lfo_updates + report['lfo']['updates']
                        model.bo3_lfo_state['updates'] = report['lfo']['cumulative_updates']
                    if not memory_pressure('after_update'):
                        history_start = time.perf_counter()
                        history.refresh(model)
                        history_seconds = time.perf_counter() - history_start
                    report['engineering_gate']['full_updates'] += 1
                    report['phases'][phase_index]['full_updates'] += 1
                else:
                    report['discarded_rollouts'].append(dict(cycle=cycle,
                        stored_decisions=int(model.rollout_buffer.pos), lanes=view.num_envs,
                        reason=report.get('stop_reason', 'quota or STOP')))
                    if model._n_updates != updates:raise RuntimeError('Partial rollout updated PPO')
                pids = [p.pid for p in batch.processes.values()]
                if len(set(pids)) != view.num_envs:
                    raise RuntimeError('Native process count differs from actual rollout lanes')
                report['cycles'].append(dict(cycle=cycle, games=report['cumulative_completed'], phase=phase_index,
                    transitions=model.num_timesteps, updates=model._n_updates, full_rollout=full,
                    rollout_shape=[model.n_steps,view.num_envs], native_pids=pids,
                    seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu,
                    update_seconds=timing['seconds'], update_cpu_seconds=timing['cpu_seconds'],
                    history_refresh_seconds=history_seconds, scalars=scalars, lfo=lfo_metrics))
                report['fast_runtime'] = fast_counts
                for relative, digest in pins.items():
                    if (cycle == 0 or report['cumulative_completed']-saved_count >= 4) and sha(ROOT/relative) != digest:
                        raise RuntimeError('Pinned source changed: '+relative)
                if memory_pressure('rollout_boundary'):
                    phase_done = world.counts == world.quotas
                    if phase_done:
                        report['phases'][phase_index]['status'] = 'COMPLETE'
                    if phase_done and phase_index == len(plans)-1:
                        report['status'] = 'PASS_PILOT' if args.mode == 'pilot' else 'PASS_TRAINING'
                    else:
                        report['status'] = 'STOPPED'
                    break
                if raw.retire:
                    phase_done = world.counts == world.quotas
                    if phase_done:
                        report['phases'][phase_index]['status'] = 'COMPLETE'
                    checkpoint = publish('phase_boundary' if phase_done and serial else
                                         'quota_boundary_partial_buffer_discarded')
                    retained = retire_lanes(view, history, model, audit.last_obs, audit.last_dones)
                    if retained is None:
                        if not phase_done:
                            raise RuntimeError('All lanes retired before exact phase quota')
                        if phase_index == len(plans)-1:
                            report['status'] = 'PASS_PILOT' if args.mode == 'pilot' else 'PASS_TRAINING'
                            break
                        batch.close()
                        completed_games.extend(world.games)
                        previous_resets.extend(world.resets)
                        previous_forfeits.extend(dict(x, phase=phase_index) for x in batch.forfeits)
                        completed_counts = [a+b for a,b in zip(completed_counts,world.counts)]
                        phase_index += 1
                        make_phase()
                        change = rebind_rollout(model, view, history)
                    else:
                        change = rebind_rollout(model, view, history, retained=retained)
                    report['optimizer_transitions'].append(dict(change, phase=phase_index, cycle=cycle))
                    model.set_logger(configure(str(out/f'scalars-phase{phase_index}-{view.num_envs}'), ['csv']))
                    sync()
                elif full and (report['cumulative_completed']-saved_count >= 4 or report['engineering_gate']['full_updates'] <= 2):
                    publish('full_update')
                model.logger.dump(model.num_timesteps)
                atomic_json(out/'report.json', report)
            else:
                raise RuntimeError('Bounded rollout safety cap exhausted')
        if report['status'].startswith('PASS'):
            sync()
            if (report['cumulative_completed'] != target or report['lane_completed'] != [target//4]*4
                    or not report['engineering_gate']['full_updates']):
                raise RuntimeError('Exact BO3 budgets/full update gate failed')
            if serial and any(p['completed'] != p['target'] or p['status'] != 'COMPLETE'
                              for p in report['phases']):
                raise RuntimeError('Serial phase accounting differs from planned complete matches')
            if serial and args.mode == 'pilot' and any(not p['full_updates'] for p in report['phases']):
                raise RuntimeError('Serial pilot requires a full PPO rollout in every phase')
            if lfo_batch and report['lfo']['updates'] != report['engineering_gate']['full_updates']:
                raise RuntimeError('LfO update count does not match complete PPO rollouts')
            if args.mode == 'pilot' and report['engineering_gate']['same_pid_resets'] < 4:
                raise RuntimeError('Pilot did not prove a subsequent same-PID match in every lane')
        if report.get('stop_reason') == 'memory_pressure':
            record_unfinished_matches()
            batch.close()
        publish('final_fresh_match_resume_only')
    except BaseException:
        report['status'] = 'FAILED'
        report['error'] = traceback.format_exc()
        raise
    finally:
        sync()
        if world and 'unfinished_matches' not in report:
            record_unfinished_matches()
        try:
            if batch:batch.close()
            report['native_closed'] = not batch or not batch.processes
        except BaseException:
            report['cleanup_error'] = traceback.format_exc()
            report['native_closed'] = False
            report['status'] = 'FAILED'
        private_dll = game/'modules/SokuRLBridge/SokuRLBridge.dll'
        report['private_dll_unchanged'] = private_dll.exists() and sha(private_dll) == args.bridge_sha
        report['dll_restored'] = report['private_dll_unchanged'] and report.get('native_closed',False)
        report['finished'] = time.time()
        atomic_json(out/'report.json', report)
        for key, value in old_env.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key] = value
    return report


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--checkpoint-sha', required=True)
    p.add_argument('--source-kind', choices=('ppo1600','bc4200','card65'), required=True)
    p.add_argument('--bridge', type=Path, required=True)
    p.add_argument('--bridge-sha', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--prepared-game', type=Path)
    p.add_argument('--resume-report', '--resume-stopped-trial', type=Path,
                   help='Verified stopped or low-memory report; checkpointed matches count toward the existing budget.')
    p.add_argument('--compact-observations', action='store_true',
                   help='Use the verified cards-enabled compact Bridge on Clear Marisa mirrors.')
    p.add_argument('--config', type=Path, default=DEFAULT_ENV)
    p.add_argument('--mode', choices=('pilot','train'), default='pilot')
    p.add_argument('--max-round', type=int, choices=(100,800), default=100,
                   help='Additional COMPLETE BO3 matches in train mode (not small rounds).')
    p.add_argument('--serial-tasks', action='store_true',
                   help='Four homogeneous lanes; God/Passive phases. Pilot16/320F, two phases.')
    p.add_argument('--ppo-only-control', action='store_true',
                   help='Explicitly select the no-LfO control for --mode train.')
    p.add_argument('--lfo-manifest', type=Path, help='Reviewed observation-only LfO calibration manifest.')
    p.add_argument('--lfo-sha', help='SHA256 of the LfO manifest.')
    p.add_argument('--seed', type=int, default=20261112)
    p.add_argument('--max-cycles', type=int, default=10000)
    return p


if __name__ == '__main__':
    # Match histories generate many distinct LSTM sequence shapes. Bound the
    # learner-local primitive cache before importing Torch or creating a model.
    os.environ['ONEDNN_PRIMITIVE_CACHE_CAPACITY'] = str(ONEDNN_CACHE_CAPACITY)
    run(parser().parse_args())
