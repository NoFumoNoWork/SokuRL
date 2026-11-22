"""Bounded native observation/calibration collection; no model or PPO updates.

Teacher NPZ is observation-only, one complete causal prefix per match/seat.
Input truth is a separate audit sidecar. No nearest-frame pseudo-labels.
"""
import argparse
from dataclasses import replace
import gzip
from itertools import chain, count
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np

from train_bo3_cards import DEFAULT_ENV, ROOT, check, sha

BO3_SAFETY_FRAMES = 40000


def teacher_row(row):
    value = np.asarray(row, dtype=np.float32).copy()
    if value.shape != (1547,) or not np.isfinite(value).all():
        raise ValueError('Finite factual1547 observation required')
    value[299:303] = 0
    value[327:329] = 0
    return value


def trajectory(rows, frames, *, teacher=True, full_match=False, safety_horizon=BO3_SAFETY_FRAMES,
               interval=4):
    from soku_rl.rl.lfo_observation import project_observations
    data = dict(schema='factual1547_v1', observations=np.stack(
        [teacher_row(x) if teacher else x for x in rows]),
        frames=np.asarray(frames, np.int64), episode_starts=np.arange(len(rows)) == 0)
    if interval not in (2, 4) or data['frames'][0] != 0 or (np.diff(data['frames']) != interval).any():
        raise ValueError('Frame-zero causal prefix on requested grid required')
    if interval == 2 and not full_match:
        raise ValueError('Two-frame prefix requires full-match archive; LFO projection is four-frame')
    if full_match:
        if not teacher or data['frames'][-1] > safety_horizon:
            raise ValueError('Invalid full-match teacher trajectory')
    else:
        project_observations(data)  # Existing finite/schema/chronology validation.
    return data


def audit_transport(frame, commands, consumed, *, segment):
    """Input frame t is consumed at observed t+1. Counters are not booleans."""
    from soku_rl.env.encoding import decode_action
    keys = [list(decode_action(x).inputs) for x in commands]
    truth = [[int(x) for x in row] for row in consumed]
    if len(keys) != 2 or any(len(x) != 8 for x in truth):
        raise ValueError('Both complete native input vectors required')
    matches = [all(int(bool(a)) == int(bool(b)) for a, b in zip(k[6:8], c[6:8]))
               for k, c in zip(keys, truth)]
    if not all(matches):
        raise RuntimeError('Submitted E/F differs from observed consumed E/F')
    return dict(segment=segment, frame=frame, consumed_frame=frame+1,
                keys=keys, consumed=truth, card_transport_matches=matches,
                source='audit_only_not_lfo')


def record_unmodified_requests(audit, submitted, requests):
    expected = {seat: (audit['frame'], command) for seat, command in enumerate(submitted)}
    if requests != expected:
        raise RuntimeError('Teacher requests were missing, out of order, or modified before submission')
    audit['teacher_requested'] = audit['keys']
    requests.clear()


class TeacherPrefix:
    """Same DangerBuilder/FactualHistoryRing, neutral executor, no input labels."""
    def __init__(self, interval=4):
        from soku_rl.rl.danger_tokens import DangerBuilder, DangerLayout
        from soku_rl.rl.factual_history_ppo import FactualHistoryRing
        self.builder = DangerBuilder(DangerLayout(special_slots=0, combat_state=True, current_only=True))
        self.ring = FactualHistoryRing()
        if interval not in (2, 4):
            raise ValueError('Teacher prefix interval must be 2 or 4 native frames')
        self.interval = interval
        self.rows, self.frames = [], []

    def observe(self, observation, segment):
        from soku_rl.env.observation.shared_native import decode_shared, SCHEMA, PUBLIC_FEATURES
        from soku_rl.rl.factual_history_ppo import FactualHistoryView
        native = decode_shared(observation, schema=SCHEMA)
        frame = int(native.world['frame'])
        self.ring.add(frame, FactualHistoryView.native_record(native))
        if frame % self.interval == 0:
            current = self.builder.build(observation[:PUBLIC_FEATURES], native,
                                         segment=segment, control=(0., 0., 0., 0.))
            self.rows.append(teacher_row(np.concatenate((current, self.ring.vector()))))
            self.frames.append(frame)

    def save(self, path, *, full_match=False, safety_horizon=BO3_SAFETY_FRAMES):
        from soku_rl.rl.lfo_observation import project_observations
        data = trajectory(self.rows, self.frames, full_match=full_match,
                          safety_horizon=safety_horizon, interval=self.interval)
        np.savez_compressed(path, **data)
        if not full_match:
            np.savez_compressed(path.with_name(path.stem+'-1541.npz'), **project_observations(data))


def self_choice(controller, native, decision):
    """Scripted exploration, not a legality oracle. Includes empty-hand attempts."""
    from soku_rl.policy.action65 import INDEX
    if controller.attack_busy:
        return INDEX['5move']
    hand = native.players[0]['cards']
    # E/F pulses are real Action65 programs. Frequent attempts deliberately
    # retain rejected/no-effect controls as well as successes.
    if decision % 8 == 0:
        return 63
    if decision % 8 == 2:
        return 64
    count = sum(x >= 0 for x in hand[::2])
    if count and 200 <= hand[0] < 220 and count >= hand[1] and decision % 2 == 0:
        return 64
    return INDEX[('5C', '6move', '5B', '4move', '2C', '5A')[decision % 6]]


def run(args, *, owned_game_root=None, on_native_frame=None, modify_teacher_commands=None,
        on_trial_complete=None, next_seed=None, on_trial_error=None,
        safety_horizon=BO3_SAFETY_FRAMES):
    import psutil
    import torch
    from omegaconf import OmegaConf
    from event_bc import private_game, package
    from game_runtime.startup import configure_game
    from bo3_native_smoke import reopen_private_game
    from soku_rl.env.encoding import AGENTS
    from soku_rl.env.hisouten_env import EpisodeConfig
    from soku_rl.env.wrappers.learning import LearningConfig, LearningInterface
    from soku_rl.env.observation.shared_native import decode_shared, SCHEMA
    from soku_rl.rl.bo3_training_env import native_batch, BO3World, BO3Vec
    from soku_rl.rl.cross_teaching import OriginalGodPolicy
    from soku_rl.rl.factual65_policy import Action65View
    from soku_rl.rl.factual_history_ppo import FactualHistoryView
    from soku_rl.rl.card_use_accounting import CardUseAccounting
    from soku_rl.rl.fast_rollout import fast_runtime
    from soku_rl.rl.source_stream import atomic_json
    from train_factual_history_bc import pin_sources

    out = args.output.resolve()
    if out.exists() or not out.is_relative_to(Path('P:/SokuRL/runs').resolve()):
        raise ValueError('Fresh private P:/SokuRL/runs output required')
    if not 4 <= args.frames <= 12000 or args.frames % 4 or not 1 <= len(args.seeds) <= 4:
        raise ValueError('Bounded4..12000F exact4F, one to four disjoint seeds required')
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError('Seeds must be disjoint')
    if args.raw_full_bo3 and (args.mode != 'teacher' or modify_teacher_commands is not None):
        raise ValueError('Full raw BO3 requires two unmodified teacher controls')
    if args.reuse_game and not args.raw_full_bo3:
        raise ValueError('Process reuse is scoped to full raw teacher BO3')
    if next_seed is not None and (not args.reuse_game or len(args.seeds) != 1):
        raise ValueError('Dynamic dispatch requires one initial seed and in-process reset')
    if safety_horizon != BO3_SAFETY_FRAMES and (not args.raw_full_bo3 or len(args.seeds) != 1
            or args.reuse_game or not BO3_SAFETY_FRAMES < safety_horizon <= 50000):
        raise ValueError('Extended horizon requires one isolated raw BO3, at most 50000 frames')
    for process in psutil.process_iter(['name', 'exe']):
        if (process.info['name'] or '').lower() != 'th123.exe':
            continue
        executable = process.info['exe']
        if owned_game_root is None or not executable or not Path(executable).resolve().is_relative_to(owned_game_root):
            raise RuntimeError('Native resource must be released by other owners first')
    if psutil.virtual_memory().available < 3*2**30:
        raise RuntimeError('One native lane requires3GiB available including2GiB reserve')
    check(args.bridge, args.bridge_sha)
    out.mkdir(parents=True)
    game = args.prepared_game.resolve() if args.prepared_game else out/'game'
    report = dict(schema='bo3_lfo_collection_v1', status='PREPARING', pid=os.getpid(),
        started=time.time(), mode=args.mode, seeds=args.seeds, seat=args.seat,
        frames_per_trial=None if args.raw_full_bo3 else args.frames, ppo_updates=0, lfo_updates=0,
        bridge_sha256=args.bridge_sha, game=str(game), trials=[],
        teacher_inputs='audit sidecar only; never NPZ',
        observation_contract='factual1547_v1,4F,per-match/seat; executor299:303/327:329 zero',
        deck='existing configured Marisa deck; unmodified', weather='clear')
    atomic_json(out/'report.json', report)
    cfg = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    episode = replace(EpisodeConfig.from_dict(cfg['episode']), max_frames=safety_horizon, combat_reward=None)
    if args.raw_full_bo3:
        report.update(termination='complete_bo3', round_forfeit_limit_frames=None,
                      safety_horizon_frames=episode.max_frames,
                      reuse_game=args.reuse_game,
                      teacher_inputs='per-frame original requests, submissions and raw consumption for both seats')
    learning = replace(LearningConfig(**cfg['wrappers']), health_potential_scale=0.)
    interface = LearningInterface(episode, learning)
    scripts = package(args.config)
    god = OriginalGodPolicy(scripts, '01_marisa_main.ai')
    batch = world = None
    old_env = {}
    pins = {}
    current = {}
    observed_file = audit_file = event_file = None
    prefixes = []
    raw_consumed = None
    book = None
    requests = {}
    cold_inventory = {}

    def env(key, value):
        old_env.setdefault(key, os.environ.get(key))
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(value)

    def native_frame(slot, native, timestep, step):
        nonlocal raw_consumed, book
        frame, segment = int(native.frameId), int(native.segmentId)
        data = timestep.diagnostics
        players = data['shared_native_context'][0].players
        if frame == 0:
            book = CardUseAccounting(args.seat, segment)
        book.observe(frame, players, data.get('native_combat_events'),
                     complete='native_combat_events' in data)
        raw_consumed = [[int(getattr(getattr(native, p).input, k))
                         for k, _ in getattr(native, p).input._fields_]
                        for p in ('p1', 'p2')]
        public = dict(segment=segment, frame=frame, round=int(native.roundId),
            scores=list(step.scores), world=dict(data['shared_native_context'][0].world),
            players=[{k:v for k,v in p.items() if k not in ('keys','deck')}
                     for p in players])
        observed_file.write(json.dumps(public)+'\n')
        if event_file is not None:
            event_file.write(json.dumps(dict(frame=frame, segment=segment, events=data['native_combat_events']),
                                        separators=(',', ':'))+'\n')
        current.update(frame=frame, segment=segment)
        if on_native_frame is not None:
            on_native_frame(output=out, row=public, events=data['native_combat_events'])

    def after_frame(slot, previous, following, commands, timestep):
        frame, segment = current['frame'], current['segment']
        submitted = [commands[a] for a in AGENTS]
        row = audit_transport(frame-1, submitted, raw_consumed, segment=segment)
        if args.raw_full_bo3:
            record_unmodified_requests(row, submitted, requests)
        audit_file.write(json.dumps(row)+'\n')
        for seat, prefix in enumerate(prefixes):
            prefix.observe(following[AGENTS[seat]], segment)

    class TeacherInterface:
        def __init__(self, base, actor, seat):
            self.base, self.actor, self.seat = base, actor, seat
        def __getattr__(self, name):
            return getattr(self.base, name)
        def prepare_command(self, command):
            frame = current['frame']
            if args.raw_full_bo3:
                if self.seat in requests:
                    raise RuntimeError('Multiple teacher requests within one native input frame')
                requests[self.seat] = frame, command
            return command if modify_teacher_commands is None else modify_teacher_commands(self.seat, frame, command)
        def command(self, ignored):
            command = self.actor.act(world.observations[args.seat][AGENTS[self.seat]]).command
            return self.prepare_command(command)

        def act(self, observation):
            decision = self.actor.act(observation)
            return replace(decision, command=self.prepare_command(decision.command))

    try:
        torch.set_num_threads(1)
        for key, value in dict(SOKURL_GAME_DIR=game, SOKURL_TRAINING_BO3=1, SOKURL_FRESH_RESET=1,
            SOKURL_HUMAN_MATCH=0, SOKURL_NATIVE_INPUT_COUNTERS=1, SOKURL_IDLE_WAIT=1,
            SOKURL_MUTE_AUDIO=1, SOKURL_COMBAT_EVENTS=1, SOKURL_COMBAT_PROVENANCE_V10=1,
            SOKURL_ANIMATION_PLAYERS_ONLY=1, SOKURL_COMPACT_OBSERVATION=0,
            SOKURL_WEATHER_HP_AUDIT=1).items():
            env(key, value)
        for key in ('SOKURL_FAST_RESET_PROVIDER', 'SOKURL_FIXED_WEATHER', 'SOKURL_ISOLATED_GAME_ROOT'):
            env(key, None)
        if args.prepared_game:
            if not game.is_relative_to(Path('P:/SokuRL').resolve()):
                raise ValueError('Private prepared game required')
            check(game/'modules/SokuRLBridge/SokuRLBridge.dll', args.bridge_sha)
            reopen_private_game(game, out)
        else:
            private_game(ROOT/'rl/runs/post-reboot-startup-20261101/game', game, bridge=args.bridge)
        configure_game(str(game))
        batch = native_batch(None if args.raw_full_bo3 else 7200, frame_hook=native_frame,
                             allow_terminal_double_ko=args.raw_full_bo3)
        batch.fresh_reset, batch.cards_disabled, batch.fixed_weather = True, False, 'clear'
        batch.configure_observation(episode.backend_observation())
        with fast_runtime() as fast:
            seeds = args.seeds if next_seed is None else chain(args.seeds, iter(next_seed, None))
            for index, seed in enumerate(seeds):
                folder = out/f'{index:02d}-{seed}'
                folder.mkdir()
                prefixes = [TeacherPrefix(), TeacherPrefix()]
                observed_file = (folder/'observations.jsonl').open('w', encoding='utf8')
                audit_file = (folder/'audit-inputs.jsonl').open('w', encoding='utf8')
                event_path = folder/'native-events.jsonl.gz'
                if args.raw_full_bo3:
                    event_file = gzip.open(event_path, 'wt', encoding='utf8', compresslevel=1)
                trial = dict(seed=seed, split=('teacher' if args.mode == 'teacher' else
                    ('fit' if index % 2 == 0 else 'calibration')), folder=str(folder), status='RUNNING')
                report['trials'].append(trial)
                world = BO3World(batch, episode, interface, dict(MarisaGod=god), seed, 1,
                                 on_frame=after_frame)
                if args.reuse_game:
                    world.cold_inventory = cold_inventory
                raw = BO3Vec(world, slots=(args.seat,))
                base = Action65View(raw, interface, scripts)
                view = FactualHistoryView(base)
                obs = view.reset()
                for seat, prefix in enumerate(prefixes):
                    prefix.observe(world.observations[args.seat][AGENTS[seat]], current['segment'])
                if args.mode == 'teacher':
                    world.interface = TeacherInterface(interface, god.spawn(seed ^ 0x724E), args.seat)
                    if modify_teacher_commands is not None or args.raw_full_bo3:
                        world.actors[args.seat] = TeacherInterface(interface, world.actors[args.seat], 1-args.seat)
                trial.update(pid=batch.processes[args.seat].pid, context=world.context[args.seat],
                             reset=world.resets[0])
                if args.reuse_game and index and trial['reset']['same_pid'] is not True:
                    raise RuntimeError('Expected an in-process reset after the previous native BO3')
                pins = pin_sources(out)
                report['status'] = 'COLLECTING'
                atomic_json(out/'report.json', report)
                rows, frames, decisions = [obs[0].copy()], [0], []
                start = time.perf_counter()
                steps = count() if args.raw_full_bo3 else range(args.frames//4)
                for decision in steps:
                    if (out/'STOP').exists():
                        break
                    native = decode_shared(base.current[0], schema=SCHEMA)
                    action = (self_choice(base.controllers[0], native, decision)
                              if args.mode == 'self' else 48)  # neutral5move, no takeover
                    before = int(native.world['frame'])
                    obs, rewards, dones, infos = view.step(np.array([action]))
                    duration = int(infos[0]['decision_native_frames'])
                    decisions.append(dict(frame=before, action=action, duration=duration,
                        forced=bool(infos[0].get('forced_input_continuation',False)),
                        submitted_through_action65=args.mode == 'self'))
                    if current['frame'] % 4 == 0:
                        rows.append(obs[0].copy()); frames.append(current['frame'])
                    if decision % 128 == 0:
                        trial.update(frames=current['frame'], decisions=len(decisions),
                                     card_evidence=book.summary())
                        atomic_json(out/'report.json', report)
                    if dones[0]:
                        break
                observed_file.close(); audit_file.close()
                observed_file = audit_file = None
                if event_file is not None:
                    event_file.close()
                    event_file = None
                if args.raw_full_bo3 and len(world.games) != 1:
                    trial.update(status='INCOMPLETE_MATCH', frames=current['frame'], partial_match=True)
                    raise RuntimeError('Full BO3 ended without a native match terminal')
                if args.raw_full_bo3:
                    trial.update(status='EXPORTING', frames=current['frame'], matches=world.games,
                                 round_forfeits=list(batch.forfeits))
                    atomic_json(out/'report.json', report)
                for seat, prefix in enumerate(prefixes):
                    prefix.save(folder/f'teacher-seat{seat}.npz', full_match=args.raw_full_bo3,
                                safety_horizon=safety_horizon)
                if args.mode == 'self':
                    data = trajectory(rows, frames, teacher=False)
                    np.savez_compressed(folder/'self.npz', **data)
                    atomic_json(folder/'self-commands.json', decisions)
                trial.update(status='COLLECTED', frames=current['frame'], decisions=len(decisions),
                    seconds=time.perf_counter()-start, matches=world.games,
                    card_evidence=book.summary(), exact4f=sum(x['duration']==4 for x in decisions),
                    source_attempts=base.controllers[0].attempts,
                    partial_match=not bool(world.games),
                    observation_files={f.name:sha(f) for f in folder.glob('*.npz')},
                    sidecar_files={f.name:sha(f) for f in folder.glob('*.jsonl')})
                if args.raw_full_bo3:
                    trial['sidecar_files'][event_path.name] = sha(event_path)
                atomic_json(out/'report.json', report)
                if on_trial_complete is not None:
                    on_trial_complete(trial)
                if not args.reuse_game:
                    batch._close_slots((args.seat,))
            report['fast_runtime'] = fast
        for name, digest in pins.items():
            check(ROOT/name, digest)
        report['status'] = 'COLLECTED_NOT_CALIBRATED'
    except BaseException as error:
        report.update(status='FAILED', error=traceback.format_exc())
        if on_trial_error is not None:
            on_trial_error(error, report)
        raise
    finally:
        if observed_file: observed_file.close()
        if audit_file: audit_file.close()
        if event_file: event_file.close()
        if batch: batch.close()
        report['native_closed'] = batch is None or not batch.processes
        report['dll_restored'] = (game/'modules/SokuRLBridge/SokuRLBridge.dll').exists() and sha(
            game/'modules/SokuRLBridge/SokuRLBridge.dll') == args.bridge_sha
        report['finished'] = time.time()
        atomic_json(out/'report.json', report)
        for key, value in old_env.items():
            if value is None: os.environ.pop(key, None)
            else: os.environ[key] = value
        print(json.dumps(dict(status=report['status'], output=str(out), native_closed=report['native_closed'])), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--bridge', type=Path, required=True)
    p.add_argument('--bridge-sha', required=True)
    p.add_argument('--prepared-game', type=Path)
    p.add_argument('--config', type=Path, default=DEFAULT_ENV)
    p.add_argument('--mode', choices=('self','teacher'), required=True)
    p.add_argument('--seeds', type=int, nargs='+', required=True)
    p.add_argument('--seat', type=int, choices=(0,1), default=0)
    p.add_argument('--frames', type=int, default=7200)
    p.add_argument('--raw-full-bo3', action='store_true',
                   help='Save both teachers unmodified on every frame through a complete BO3')
    p.add_argument('--reuse-game', action='store_true',
                   help='Reuse the private game process between complete raw teacher matches')
    return p


if __name__ == '__main__':
    run(parser().parse_args())
