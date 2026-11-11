"""Bounded, explicit-checkpoint grounded PPO over four fixed opponent roles.

No implicit BC initialization or interrupted-rollout recovery. Published models
are verified full model/Adam checkpoints; resumption always starts fresh matches.
Importing this module does not prepare a game, load a model, or start a worker.
"""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import traceback
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
STORAGE = Path('P:/SokuRL/runs')
REWARD_PARENT = STORAGE/'curriculum3100-3500-20261109/cirno100-second'
ENVIRONMENT = REWARD_PARENT/'environment.yaml'
BRIDGE = STORAGE/'fresh-reset-new-roles-20261108/build/Release/SokuRLBridge.dll'
BRIDGE_SHA = '47ede4332ddd484ffab880044291ef69a0a10293ee1c8dc380d174ffc6193157'
TEMPLATE = ROOT/'rl/runs/post-reboot-startup-20261101/game'
SCHEMA = 'grounded_four_role_course_v1'
ROLES = (
    dict(name='marisa_god', character=1, script='01_marisa_main.ai', profile='god'),
    dict(name='youmu_god', character=5, script='05_youmu_main.ai', profile='god'),
    dict(name='cirno_god', character=16, script='16_chirno_main.ai', profile='god'),
    dict(name='marisa_passive', character=1, script=None, profile='evasive_keepaway'),
)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f'File identity mismatch: {path}')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def checkpoint_kind(path):
    """Classify metadata explicitly, never try a second loader after failure."""
    with zipfile.ZipFile(path) as archive:
        data = json.loads(archive.read('data'))
        if not {'policy.pth', 'policy.optimizer.pth'} <= set(archive.namelist()):
            raise ValueError('Full PPO policy and optimizer ZIP required; no BC initialization')
    if 'grounding_contract' in data:
        if data['grounding_contract'] != 'id_preserving_physical_prediction_v1':
            raise ValueError('Unknown grounded checkpoint contract')
        return 'grounded'
    features = data.get('policy_kwargs', {}).get('features_extractor_class', '')
    if 'CurrentFeatures1547' not in str(features):
        raise ValueError('Explicit factual1547 PPO source required')
    return 'factual'


def effective_target(target, smoke):
    if type(target) is not int or not 4 <= target <= 800 or target % 4:
        raise ValueError('Course target must be a multiple of four, between4 and800')
    if smoke not in (None, 0, 4):
        raise ValueError('Smoke is explicitly zero or four completed games')
    return target if smoke is None else smoke


def role_counts(games):
    """Validate completed identities, causal episode order and seat balance."""
    counts = [0]*len(ROLES)
    for row in games:
        context = row['context']
        role = context['grounded_role_index']
        if type(role) is not int or not 0 <= role < len(ROLES):
            raise ValueError('Invalid completed opponent role')
        ordinal = context['grounded_episode_index']
        if ordinal != counts[role] or context['grounded_role'] != ROLES[role]['name']:
            raise ValueError('Completed role ledger has a gap, duplicate or wrong identity')
        seat = row['learner_seat']
        if seat != (role + ordinal) % 2:
            raise ValueError('Completed learner seat differs from balanced schedule')
        match = context['match']
        if (match[f'player_{1-seat}']['character'] != ROLES[role]['character']
                or match[f'player_{seat}']['character'] != 1):
            raise ValueError('Completed native matchup differs from its role')
        counts[role] += 1
    return counts


def active_roles(games, target):
    counts = role_counts(games)
    if any(n > target//4 for n in counts):
        raise RuntimeError('Completed per-role budget exceeded')
    return tuple(i for i, n in enumerate(counts) if n < target//4)


def block_target(games, target):
    """25 per role per block; full four-lane startup returns every100 games."""
    counts = role_counts(games)
    return min(target, (min(counts)//25 + 1)*100)


def native_processes(game, lanes):
    import psutil
    expected = (Path(game)/'th123.exe').resolve()
    rows = []
    for process in psutil.process_iter(['name', 'exe', 'create_time']):
        try:
            if ((process.info['name'] or '').lower() == 'th123.exe'
                    and process.info['exe'] and Path(process.info['exe']).resolve() == expected):
                rows.append(dict(pid=process.pid, created=process.info['create_time'], exe=str(expected)))
        except (OSError, psutil.Error):
            continue
    if len(rows) != lanes or len({r['pid'] for r in rows}) != lanes:
        raise RuntimeError(f'Expected {lanes} distinct assigned native processes, found {len(rows)}')
    return rows


class FixedRoleStarts:
    """One role per lane; completed ordinals survive lane retirement/restart."""
    def __init__(self, raw, scripts, games, target, seed, *, opponents=None, setups=None):
        from soku_rl.rl.curriculum import FixedOpponentSchedule
        self.raw, self.original = raw, raw._reset_slots
        self.indices = active_roles(games, target)
        self.completed = role_counts(games)
        self.quota = target//4
        self.seed = seed
        self.opened = [0]*len(self.indices)
        self.current = {}
        self.previous = {}
        self.stop_after_step = False
        if opponents is None:
            from soku_rl.rl.cross_teaching import OriginalGodPolicy
            from soku_rl.rl.passive_opponents import PassiveOpponent
            opponents = [OriginalGodPolicy(scripts, role['script']) for role in ROLES[:3]]
            opponents.append(PassiveOpponent('evasive_keepaway'))
        if setups is None:
            from soku_rl.env.match import PlayerSetup
            setups = [PlayerSetup(role['character'], 0, 0) for role in ROLES]
        raw.opponents, raw.setups = list(opponents), list(setups)
        owner = self

        class Schedule(FixedOpponentSchedule):
            def observe(self, context, info):
                # Runs before OpponentMixtureVecEnv considers automatic reset.
                # Stop every reset in this terminal batch when any role is done.
                if context['grounded_episode_index'] + 1 >= owner.quota:
                    owner.stop_after_step = True
                    raw.auto_reset = False
                return {}

        raw.curriculum = Schedule()
        raw.auto_reset = True
        raw._reset_slots = self.reset

    def reset(self, seeds):
        for slot in seeds:
            role = self.indices[slot]
            ordinal = self.completed[role] + self.opened[slot]
            if ordinal >= self.quota or self.stop_after_step:
                raise RuntimeError('Refusing to open a native game beyond its role quota')
            world, opponent = np.random.SeedSequence([self.seed, role, ordinal]).generate_state(2)
            old_rng = self.raw.rng
            self.raw.rng = np.random.default_rng(int(opponent))
            self.raw.player = (role + ordinal) % 2
            self.raw.probabilities = np.eye(len(ROLES))[role]
            try:
                self.original({slot: int(world)})
            finally:
                self.raw.rng = old_rng
            self.previous[slot] = self.current.get(slot)
            self.current[slot] = dict(character=ROLES[role]['character'], profile=ROLES[role]['profile'])
            self.opened[slot] += 1
            self.raw.episode_context[slot].update(grounded_role=ROLES[role]['name'],
                grounded_role_index=role, grounded_episode_index=ordinal,
                seat_rule='alternate completed episode ordinal within each role')

    def snapshot(self):
        return [dict(slot=slot, role=ROLES[role]['name'], current=ROLES[role]['character'],
                     character=ROLES[role]['character'], profile=ROLES[role]['profile'],
                     previous=self.previous.get(slot), opened=self.opened[slot])
                for slot, role in enumerate(self.indices)]

    def discarded(self, games):
        counts = role_counts(games)
        return [dict(role=ROLES[role]['name'], episode_index=self.completed[role]+self.opened[slot]-1,
                     slot=slot, frames=int(self.raw.lengths[slot]), reason='phase closed; fresh match on continuation')
                for slot, role in enumerate(self.indices)
                if self.opened[slot] and self.completed[role]+self.opened[slot] > counts[role]]


def rng_state():
    import torch
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state())


def restore_rng(state):
    import torch
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])


@contextmanager
def preserve_rng():
    state = rng_state()
    try:
        yield
    finally:
        restore_rng(state)


def load_model(path, env=None, *, seed=20261111, model_class=None, classifier=checkpoint_kind):
    if model_class is None:
        from soku_rl.rl.grounded_ppo import GroundedPPO
        model_class = GroundedPPO
    with preserve_rng():
        if classifier(path) == 'grounded':
            return model_class.load(path, env=env, device='cpu', force_reset=True)
        return model_class.from_factual(path, env=env, seed=seed)


def save_verified(model, path, *, model_class=None):
    from soku_rl.rl.source_training import tree_equal
    if model_class is None:
        from soku_rl.rl.grounded_ppo import GroundedPPO
        model_class = GroundedPPO
    policy = deepcopy(model.policy.state_dict())
    optimizer = deepcopy(model.policy.optimizer.state_dict())
    counters = (model.num_timesteps, model._n_updates)
    model.save(path)
    with preserve_rng():
        restored = model_class.load(path, device='cpu')
    if (not tree_equal(policy, restored.policy.state_dict())
            or not tree_equal(optimizer, restored.policy.optimizer.state_dict())
            or counters != (restored.num_timesteps, restored._n_updates)):
        raise RuntimeError('Grounded full policy/Adam/counter checkpoint roundtrip mismatch')
    return restored


def publish_checkpoint(model, out, report, boundary, *, verifier=save_verified):
    """Publish receipt last; an interrupted write cannot advertise a new model."""
    import torch
    from soku_rl.rl.source_stream import atomic_json
    if boundary not in ('full_update', 'fresh_match_boundary', 'offline_conversion'):
        raise ValueError('Explicit checkpoint boundary required')
    role_counts(report['training_games'])
    generation = len(report['checkpoints'])+1
    folder = out/'checkpoints'/f'{generation:06d}'
    folder.mkdir(parents=True, exist_ok=False)
    path = folder/'model.zip'
    verifier(model, path)
    atomic_json(folder/'ledger.json', dict(schema=SCHEMA, games=report['training_games'],
        phase=report.get('phase'), discarded_native=report['discarded_native'],
        discarded_rollouts=report['discarded_rollouts']))
    torch.save(rng_state(), folder/'rng.pt')
    receipt = dict(schema=SCHEMA, generation=generation, path=str(path), sha256=digest(path),
        completed_games=len(report['training_games']), role_counts=role_counts(report['training_games']),
        parent_games=report['parent_games'], transitions=model.num_timesteps, updates=model._n_updates,
        boundary=boundary, resume='fresh native matches only; no live LSTM/rollout/Lua restore',
        ledger=str(folder/'ledger.json'), ledger_sha256=digest(folder/'ledger.json'),
        rng=str(folder/'rng.pt'), rng_sha256=digest(folder/'rng.pt'), verified=True,
        published=time.time(), receipt=str(folder/'receipt.json'))
    atomic_json(folder/'receipt.json', receipt)
    atomic_json(out/'latest-checkpoint.json', receipt)
    report['checkpoints'].append(receipt)
    for threshold in (200, 400, 600, 800):
        if receipt['completed_games'] >= threshold and str(threshold) not in report['milestones']:
            report['milestones'][str(threshold)] = receipt
    atomic_json(out/'report.json', report)
    return receipt


def effective_settings(model):
    return dict(**{key:getattr(model, key) for key in ('n_steps', 'batch_size', 'n_epochs',
        'gamma', 'gae_lambda', 'critic_gae_lambda', 'ent_coef', 'vf_coef', 'max_grad_norm',
        'normalize_advantage', 'target_kl', 'grounding_coefficient', 'grounding_gradient_ratio')},
        learning_rate=model.lr_schedule(1), clip_range=model.clip_range(1),
        optimizer_groups=[{k:v for k,v in group.items() if k in ('group_name','lr','eps','betas','weight_decay')}
                          for group in model.policy.optimizer.param_groups],
        observation_width=int(model.observation_space.shape[0]), actions=int(model.action_space.n),
        actor_lstm_hidden=model.policy.lstm_actor.hidden_size,
        critic_lstm_hidden=model.policy.lstm_critic.hidden_size,
        decision_frames=4, device=str(model.device), cpu_threads=1)


@contextmanager
def measure_update(model):
    """Time only train(); remove the temporary method before checkpointing."""
    prior = model.__dict__.get('train')
    original = model.train
    timing = dict(seconds=0., cpu_seconds=0.)
    def measured():
        start, cpu = time.perf_counter(), time.process_time()
        try:
            return original()
        finally:
            timing['seconds'] += time.perf_counter()-start
            timing['cpu_seconds'] += time.process_time()-cpu
    model.train = measured
    try:
        yield timing
    finally:
        if prior is None:
            del model.train
        else:
            model.train = prior


def previous_stage(args, target):
    """Only an explicitly completed course stage can charge prior pilot games."""
    if not args.previous_completed:
        return [], None
    root = args.previous_completed.resolve()
    previous = read_json(root/'report.json')
    if (previous.get('schema') != SCHEMA or previous.get('status') != 'PASS_TRAINING'
            or not previous.get('dll_restored') or previous['seed'] != args.seed
            or previous['parent_games'] != args.parent_games
            or previous.get('roles') != list(ROLES)
            or not 0 < len(previous['training_games']) < target
            or len(previous['training_games']) != previous['stage_target']):
        raise ValueError('Completed, restored, matching smaller course stage required')
    if args.checkpoint.resolve() != (root/'final.zip').resolve() or args.checkpoint_sha != previous['final_sha256']:
        raise ValueError('Continuation must use the completed stage final checkpoint')
    check_hash(args.checkpoint, args.checkpoint_sha)
    counts = role_counts(previous['training_games'])
    if len(set(counts)) != 1:
        raise ValueError('Previous stage must have completed every role quota')
    receipt = read_json(previous['final_checkpoint_receipt'])
    if receipt['sha256'] != args.checkpoint_sha or receipt['completed_games'] != len(previous['training_games']):
        raise ValueError('Completed stage checkpoint and ledger count differ')
    check_hash(receipt['ledger'], receipt['ledger_sha256'])
    if read_json(receipt['ledger'])['games'] != previous['training_games']:
        raise ValueError('Completed checkpoint ledger differs from report')
    check_hash(receipt['rng'], receipt['rng_sha256'])
    return deepcopy(previous['training_games']), previous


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
    from soku_rl.rl import grounding_targets  # Include lazy training code in source pins.

    target = effective_target(args.target, args.smoke)
    if type(args.parent_games) is not int or args.parent_games < 0 or args.seed < 0:
        raise ValueError('Nonnegative explicit parent count and seed required')
    if len(args.checkpoint_sha) != 64 or any(c not in '0123456789abcdef' for c in args.checkpoint_sha):
        raise ValueError('Explicit lowercase SHA256 required')
    check_hash(args.checkpoint, args.checkpoint_sha)
    games, previous = previous_stage(args, target)
    if previous:
        try:
            owner = psutil.Process(previous['pid'])
            if owner.create_time() == previous['process_created']:
                raise RuntimeError('Previous stage owner has not exited')
        except psutil.NoSuchProcess:
            pass
    out = args.output.resolve()
    if out.exists() or not out.is_relative_to(STORAGE.resolve()):
        raise ValueError('Fresh P:/SokuRL/runs output required')
    if target and (any((p.info['name'] or '').lower() == 'th123.exe' for p in psutil.process_iter(['name']))
                   or psutil.virtual_memory().available < 6*1024**3):
        raise RuntimeError('Four-lane startup requires free native resources and6GiB headroom')
    check_hash(BRIDGE, BRIDGE_SHA)
    reward, binding = parent_reward(REWARD_PARENT)
    if previous and previous['reward_binding'] != binding:
        raise ValueError('Previous stage reward binding changed')
    out.mkdir(parents=True)
    report = dict(schema=SCHEMA, status='PREPARING', pid=os.getpid(),
        process_created=psutil.Process().create_time(), started=time.time(), seed=args.seed,
        source_checkpoint=str(args.checkpoint.resolve()), source_sha256=args.checkpoint_sha,
        environment_source=str(ENVIRONMENT), environment_sha256=digest(ENVIRONMENT),
        source_kind=checkpoint_kind(args.checkpoint), parent_games=args.parent_games,
        game_offset=args.parent_games, display_offset=args.parent_games,
        student_games_target=target, course_target=args.target, stage_target=target,
        training_games=games, cumulative_completed=len(games),
        lineage_completed=args.parent_games+len(games), cycles=[], checkpoints=[], milestones={},
        roles=list(ROLES), lanes=[], evaluation_games=0, bc_updates=0, reward_binding=binding,
        scheduling='25 completed per role per100-game block; four lanes at each block start; retire quota tails',
        weather='original natural', cards_disabled=True, discarded_native=[], discarded_rollouts=[],
        previous_completed=str(args.previous_completed) if previous else None,
        engineering_gate=dict(required_full_updates=2, passed=0), dll_restored=None,
        resume='completed stage only; fresh matches, no arbitrary mid-run resume')
    atomic_json(out/'report.json', report)
    original_reward = hisouten_env.CombatReward
    hisouten_env.CombatReward = reward
    dll = None
    pins = {}
    model = None
    current_audit = None
    prefix = list(games)
    old_env = {}
    def set_env(name, value):
        old_env.setdefault(name, os.environ.get(name))
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = str(value)
    def verify_sources():
        check_hash(args.checkpoint, args.checkpoint_sha)
        check_hash(ENVIRONMENT, report['environment_sha256'])
        check_hash(binding['source'], binding['sha256'])
        check_hash(BRIDGE, BRIDGE_SHA)
        for relative, value in pins.items():
            check_hash(ROOT/relative, value)
    def synchronize():
        if current_audit is not None:
            report['training_games'] = prefix + [dict(row, phase=report['phase']) for row in current_audit.episodes]
        active_roles(report['training_games'], target)
        report['cumulative_completed'] = len(report['training_games'])
        report['lineage_completed'] = args.parent_games+len(report['training_games'])
        report['role_completed'] = dict(zip((r['name'] for r in ROLES), role_counts(report['training_games'])))

    try:
        for key in ('TEMP','TMP','TORCH_HOME','CUDA_CACHE_PATH','MPLCONFIGDIR'):
            folder=out/key; folder.mkdir(); set_env(key, folder)
        torch.set_num_threads(1)
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
        model = load_model(args.checkpoint, seed=args.seed)
        if not model.policy.optimizer.state or model.action_space.n != 63 or model.observation_space.shape != (1547,):
            raise ValueError('Full1547/63 PPO optimizer required')
        report['effective_settings'] = effective_settings(model)
        report.update(initial_transitions=model.num_timesteps, initial_updates=model._n_updates)
        if previous:
            receipt = read_json(previous['final_checkpoint_receipt'])
            # Explicitly selected, locally hash-verified completed-stage state.
            restore_rng(torch.load(receipt['rng'], map_location='cpu', weights_only=False))
        pins = pin_sources(out)
        plan = ROOT/'rl/config/id_grounded_ppo.json'
        pins[plan.relative_to(ROOT).as_posix()] = digest(plan)
        target_plan = out/'code/rl/config/id_grounded_ppo.json'
        target_plan.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(plan, target_plan)
        identity = read_json(out/'identity.json')
        identity['files'] = pins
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
        # Network/optimizer settings above are read from the model, not this legacy YAML.
        OmegaConf.save(OmegaConf.create(cfg), out/'environment.yaml')
        first = publish_checkpoint(model, out, report, 'offline_conversion')
        current = Path(first['path'])
        if target:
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
                while active_roles(report['training_games'], target):
                    verify_sources()
                    cap = block_target(report['training_games'], target)
                    indices = active_roles(report['training_games'], cap)
                    lanes = len(indices)
                    folder = out/f'phase-{phase}'; folder.mkdir()
                    report['phase'] = phase
                    report['block_target'] = cap
                    report['active_lanes'] = lanes
                    prefix = list(report['training_games'])
                    current_audit = None
                    starts = None
                    with evaluation.native_view(cfg, folder, 'student', args.seed+phase, lanes, scripts) as (raw, base, backend):
                        starts = FixedRoleStarts(raw, scripts, prefix, cap, args.seed)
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
                                if any('episode' in info for info in self.locals['infos']):
                                    atomic_json(out/'report.json', report)
                                return result and not starts.stop_after_step

                        current_audit = QuotaAudit(folder)
                        callbacks = CallbackList([history, response, DecisionCount(response), current_audit, numeric])
                        report.update(status='TRAINING', runtime_identity=backend.identity)
                        atomic_json(out/'report.json', report)
                        try:
                            while not starts.stop_after_step:
                                if (out/'STOP').exists():
                                    raise RuntimeError('Explicit STOP requested')
                                if len(report['cycles']) >= 100000:
                                    raise RuntimeError('Finite rollout safety cap reached')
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
                                        raise RuntimeError('Real rollout lane/duration shape differs from declared parallelism')
                                    processes = native_processes(out/'game', lanes)
                                    if parameter_hash(model.policy) == before or model._n_updates <= updates:
                                        raise RuntimeError('Full PPO rollout failed to update')
                                    metrics = {k:float(v) for k,v in model.logger.name_to_value.items()
                                               if k.startswith('train/') and isinstance(v,(int,float,np.number))}
                                    for key in ('train/grounding_loss','train/grounding_auxiliary_grad','train/grounding_valid_fraction'):
                                        if not math.isfinite(metrics.get(key, float('nan'))) or metrics[key] <= 0:
                                            raise RuntimeError('Missing/nonfinite/zero grounding gate: '+key)
                                    refresh = time.perf_counter(); history.refresh(model)
                                    refresh_seconds = time.perf_counter()-refresh
                                else:
                                    metrics, refresh_seconds, processes = {}, 0., []
                                    if parameter_hash(model.policy) != before or model._n_updates != updates:
                                        raise RuntimeError('Quota-partial rollout updated parameters')
                                    report['discarded_rollouts'].append(dict(phase=phase,
                                        decisions=int(model.rollout_buffer.pos), lanes=lanes,
                                        reason='role quota; completed episodes remain charged'))
                                count = len(report['training_games'])
                                row = dict(games=count, transitions=model.num_timesteps, updates=model._n_updates,
                                    full_rollout=full, seconds=elapsed, cpu_seconds=cpu_elapsed,
                                    update_seconds=update['seconds'], update_cpu_seconds=update['cpu_seconds'],
                                    rollout_shape=[model.n_steps, lanes], active_lanes=lanes,
                                    native_processes=processes, block_target=cap,
                                    rollout_and_learn_overhead_seconds=max(0.,elapsed-update['seconds']),
                                    history_refresh_seconds=refresh_seconds, scalars=metrics,
                                    rss_bytes=psutil.Process().memory_info().rss,
                                    available_bytes=psutil.virtual_memory().available,
                                    numerics=numeric.records[-1] if full else None)
                                report['cycles'].append(row)
                                model.logger.record('time/total_timesteps', model.num_timesteps)
                                model.logger.dump(model.num_timesteps)
                                gate = full and report['engineering_gate']['passed'] < 2
                                if gate or (full and count-last_checkpoint_count >= 20):
                                    verify_sources()
                                    publish_checkpoint(model, out, report, 'full_update')
                                    last_checkpoint_count = count
                                    if gate:
                                        report['engineering_gate']['passed'] += 1
                                report['effective_settings'] = effective_settings(model)
                                report['lanes'] = starts.snapshot()
                                atomic_json(out/'report.json', report)
                                atomic_json(out/'progress.json', dict(status='TRAINING', cumulative_completed=count,
                                    transitions=model.num_timesteps, updates=model._n_updates, phase=phase,
                                    lanes=report['lanes'], at=time.time()))
                        finally:
                            synchronize()
                            report['discarded_native'].extend(starts.discarded(report['training_games']))
                    # All workers are closed before publishing a restart boundary.
                    check_hash(dll, BRIDGE_SHA)
                    verify_sources()
                    last = publish_checkpoint(model, out, report, 'fresh_match_boundary')
                    current = Path(last['path'])
                    last_checkpoint_count = len(report['training_games'])
                    current_audit = None
                    phase += 1
                report['fast_runtime'] = fast_counts
            if report['engineering_gate']['passed'] < 2:
                raise RuntimeError('Course ended without two verified full grounding updates')
        synchronize()
        verify_sources()
        if len(report['training_games']) != target or role_counts(report['training_games']) != [target//4]*4:
            raise RuntimeError('Exact four-role completed budget not reached')
        last = report['checkpoints'][-1]
        shutil.copyfile(last['path'], out/'final.zip')
        check_hash(out/'final.zip', last['sha256'])
        report.update(status='PASS_TRAINING' if target else 'PASS_OFFLINE',
            final_sha256=last['sha256'], final_checkpoint_receipt=last['receipt'],
            finished=time.time(), dll_restored=True if dll else None)
    except BaseException:
        if current_audit is not None:
            report['training_games'] = prefix + [dict(row, phase=report['phase']) for row in current_audit.episodes]
        report.update(status='BLOCKED', error=traceback.format_exc(), finished=time.time(),
            cumulative_completed=len(report['training_games']),
            lineage_completed=args.parent_games+len(report['training_games']))
        raise
    finally:
        hisouten_env.CombatReward = original_reward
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
        atomic_json(out/'report.json', report)
        atomic_json(out/'progress.json', dict(status=report['status'],
            cumulative_completed=len(report['training_games']),
            transitions=model.num_timesteps if model is not None else None,
            updates=model._n_updates if model is not None else None,
            phase=report.get('phase',0), at=time.time()))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--checkpoint-sha', required=True)
    p.add_argument('--parent-games', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--target', type=int, default=800, help='Complete course games, including an explicit previous pilot')
    p.add_argument('--seed', type=int, default=20261111)
    p.add_argument('--smoke', nargs='?', const=4, type=int, choices=(0,4),
                   help='0: offline conversion only; 4: four charged native PPO games, no evaluation')
    p.add_argument('--previous-completed', type=Path,
                   help='Explicit smaller PASS_TRAINING stage; its completed games count toward --target')
    return p


if __name__ == '__main__':
    run(parser().parse_args())
