"""Frozen original God AI versus responsive passive: native BO3 survival receipts.

One worker owns one private game and one fixed seat. Indices are disjoint across
workers; paired indices share a world seed and exchange seats. No learner exists.
"""
import argparse
from contextlib import closing
from dataclasses import replace
import gzip
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import time
import traceback

import numpy as np
from omegaconf import OmegaConf
import psutil

from event_bc import package, private_game
from collect_bo3_lfo import TeacherPrefix, audit_transport
from train_bo3_cards import DEFAULT_ENV, ROOT, check, sha
from game_runtime.startup import configure_game
from soku_rl.env.encoding import AGENTS
from soku_rl.env.hisouten_env import EpisodeConfig
from soku_rl.env.wrappers.learning import LearningConfig, LearningInterface
from soku_rl.rl.bo3_training_env import BO3Vec, BO3World, native_batch
from soku_rl.rl.cross_teaching import OriginalGodPolicy
from soku_rl.rl.passive_opponents import PassiveOpponent
from soku_rl.rl.source_stream import atomic_json


MASTER_SEED = 2026112201
ROUND_LIMIT = 7200
SAFETY_FRAMES = 40000


def seed_for(index):
    return int(np.random.SeedSequence([MASTER_SEED, index // 2]).generate_state(1)[0] % 0xFFFFFFFF)


def teacher_seed(index):
    return int(np.random.SeedSequence([MASTER_SEED, index, 71]).generate_state(1)[0] % 0xFFFFFFFF)


def claim(queue, seat):
    with closing(sqlite3.connect(queue, timeout=30)) as db:
        with db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT id FROM jobs WHERE seat=? AND status=? ORDER BY id LIMIT 1',
                             (seat, 'PENDING')).fetchone()
            if row is None:
                return None
            index = int(row[0])
            db.execute('UPDATE jobs SET status=?, owner=?, claimed=? WHERE id=? AND status=?',
                       ('CLAIMED', os.getpid(), time.time(), index, 'PENDING'))
            return index


def finish(queue, index):
    with closing(sqlite3.connect(queue, timeout=30)) as db:
        with db:
            db.execute('BEGIN IMMEDIATE')
            updated = db.execute('UPDATE jobs SET status=?, finished=? WHERE id=? AND status=? AND owner=?',
                                 ('DONE', time.time(), index, 'CLAIMED', os.getpid()))
            if updated.rowcount != 1:
                raise RuntimeError('Queue completion ownership changed')


class GodInterface:
    def __init__(self, base, world, slot, god, indices):
        self.base, self.world, self.slot = base, world, slot
        self.god, self.indices = god, indices
        self.ordinal, self.actor = None, None
        self.commands = 0

    def __getattr__(self, name):
        return getattr(self.base, name)

    def command(self, ignored):
        ordinal = self.world.context[self.slot]['match_ordinal']
        if ordinal != self.ordinal:
            self.ordinal = ordinal
            self.actor = self.god.spawn(teacher_seed(self.indices[ordinal]))
        self.commands += 1
        seat = self.world.lanes[self.slot][1]
        return self.actor.act(self.world.observations[self.slot][AGENTS[seat]]).command


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--indices', type=int, nargs='*', default=[])
    ap.add_argument('--queue-db', type=Path)
    ap.add_argument('--seat', type=int, choices=(0, 1))
    ap.add_argument('--config', type=Path, default=DEFAULT_ENV)
    ap.add_argument('--bridge', type=Path, required=True)
    ap.add_argument('--bridge-sha', required=True)
    ap.add_argument('--observation-interval', type=int, choices=(2, 4), default=4)
    args = ap.parse_args()
    indices = list(args.indices)
    dynamic = args.queue_db is not None
    if dynamic:
        if indices or args.seat not in (0, 1) or not args.queue_db.is_file():
            raise ValueError('Dynamic worker requires a queue DB and fixed seat, without indices')
        seat = args.seat
    else:
        if not indices or len(indices) > 25 or len(set(indices)) != len(indices):
            raise ValueError('One to 25 disjoint match indices required')
        if any(i < 0 or i >= 100 or i % 2 != indices[0] % 2 for i in indices):
            raise ValueError('Indices must be within 0..99 and use one fixed teacher seat')
        seat = indices[0] % 2
    out = args.output.resolve()
    if out.exists() or not out.is_relative_to(Path('P:/SokuRL/runs').resolve()):
        raise ValueError('Fresh private P:/SokuRL/runs output required')
    check(args.bridge, args.bridge_sha)
    out.mkdir(parents=True)
    game = out/'game'
    report = dict(schema='god_responsive_survival_bo3_v1', status='PREPARING',
                  started=time.time(), pid=os.getpid(), pid_created=psutil.Process().create_time(),
                  tool_sha256=sha(Path(__file__)), indices=indices, teacher_seat=seat,
                  world_seeds=[seed_for(i) for i in indices], master_seed=MASTER_SEED,
                  round_limit=ROUND_LIMIT, safety_frames=SAFETY_FRAMES,
                  observation_interval=args.observation_interval,
                  ppo_updates=0, cards_disabled=False, weather='clear',
                  bridge_sha256=args.bridge_sha, git_sha=subprocess.check_output(
                      ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(), games=[])
    atomic_json(out/'report.json', report)
    batch = None
    old_env = {}
    def env(name, value):
        old_env[name] = os.environ.get(name)
        if value is None: os.environ.pop(name, None)
        else: os.environ[name] = str(value)
    try:
        cfg = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
        episode = replace(EpisodeConfig.from_dict(cfg['episode']), max_frames=SAFETY_FRAMES,
                          combat_reward=None)
        learning = replace(LearningConfig(**cfg['wrappers']), health_potential_scale=0.)
        interface = LearningInterface(episode, learning)
        scripts = package(args.config)
        god = OriginalGodPolicy(scripts, '01_marisa_main.ai')
        passive = PassiveOpponent('responsive_keepaway')
        report['identities'] = dict(god_fingerprint=god.fingerprint, passive=passive.identity())
        for name, value in dict(SOKURL_GAME_DIR=game, SOKURL_TRAINING_BO3=1,
            SOKURL_FRESH_RESET=1, SOKURL_HUMAN_MATCH=0, SOKURL_NATIVE_INPUT_COUNTERS=1,
            SOKURL_IDLE_WAIT=1, SOKURL_MUTE_AUDIO=1, SOKURL_COMBAT_EVENTS=1,
            SOKURL_COMBAT_PROVENANCE_V10=1, SOKURL_WEATHER_HP_AUDIT=1,
            SOKURL_ANIMATION_PLAYERS_ONLY=1, SOKURL_COMPACT_OBSERVATION=0).items():
            env(name, value)
        for name in ('SOKURL_FAST_RESET_PROVIDER', 'SOKURL_FIXED_WEATHER',
                     'SOKURL_ISOLATED_GAME_ROOT'):
            env(name, None)
        private_game(ROOT/'rl/runs/post-reboot-startup-20261101/game', game, bridge=args.bridge)
        configure_game(str(game))
        slot = seat
        lanes = tuple(('MarisaPassive', s % 2) for s in range(4))
        ended_actors = {}
        commands = [0, 0]
        world = None
        captured = {}
        trace = None
        prefixes = None
        reference_prefixes = None
        def frame_hook(lane, raw, timestep, step):
            data = timestep.diagnostics
            public = data['shared_native_context'][0]
            consumed = [[int(getattr(getattr(raw, player).input, key))
                         for key, _ in getattr(raw, player).input._fields_]
                        for player in ('p1', 'p2')]
            captured[lane] = dict(segment=int(raw.segmentId), frame=int(raw.frameId),
                round=int(raw.roundId), scores=list(step.scores),
                world=dict(public.world),
                players=[{key:value for key,value in player.items()
                          if key not in ('keys','deck')} for player in public.players],
                consumed=consumed,
                events=data.get('native_combat_events', []))
            if step.terminated:
                ended_actors[world.context[lane]['match_ordinal']] = world.actors[lane].report()
        def on_frame(lane, previous, following, submitted, state):
            nonlocal trace, prefixes, reference_prefixes
            if not previous or not following:
                raise RuntimeError('God/passive causal observations required')
            row = dict(captured[lane])
            source = [submitted[agent] for agent in AGENTS]
            row['input_audit'] = audit_transport(row['frame']-1, source,
                row['consumed'], segment=row['segment'])
            trace.write(json.dumps(row, separators=(',', ':'))+'\n')
            for player, prefix in enumerate(prefixes):
                prefix.observe(following[AGENTS[player]], row['segment'])
                if reference_prefixes is not None:
                    reference_prefixes[player].observe(following[AGENTS[player]], row['segment'])
            commands[0] += 1
            commands[1] += 1
        batch = native_batch(ROUND_LIMIT, frame_hook=frame_hook, lanes=lanes)
        batch.fresh_reset, batch.cards_disabled, batch.fixed_weather = True, False, 'clear'
        batch.configure_observation(episode.backend_observation())
        if dynamic:
            first = claim(args.queue_db, seat)
            if first is None:
                raise RuntimeError('Dynamic worker launched with no pending match')
            indices.append(first)
            report['indices'] = list(indices)
            report['world_seeds'] = [seed_for(first)]
            atomic_json(out/'report.json', report)
        world = BO3World(batch, episode, interface, {'MarisaPassive':passive},
            MASTER_SEED, 100 if dynamic else len(indices), on_frame=on_frame, lanes=lanes,
            world_seed_overrides={(slot, n):seed_for(index) for n,index in enumerate(indices)})
        def restart_budget(completed, in_flight, resets):
            if not dynamic or (out.parent/'STOP').exists():
                return 0 if dynamic else resets
            next_index = claim(args.queue_db, seat)
            if next_index is None:
                return 0
            ordinal = world.counts[slot]
            if ordinal != len(indices):
                raise RuntimeError('Dynamic claim and match ordinal diverged')
            indices.append(next_index)
            world.world_seed_overrides[(slot, ordinal)] = seed_for(next_index)
            report['indices'] = list(indices)
            report['world_seeds'] = [seed_for(i) for i in indices]
            atomic_json(out/'report.json', report)
            return 1
        raw = BO3Vec(world, slots=(slot,), restart_budget=restart_budget if dynamic else None)
        raw.reset()
        wrapper = GodInterface(interface, world, slot, god, indices)
        world.interface = wrapper
        def start_capture(ordinal):
            nonlocal trace, prefixes, reference_prefixes
            folder = out/f'{indices[ordinal]:03d}'
            folder.mkdir()
            trace = gzip.open(folder/'native-frames.jsonl.gz', 'wt', encoding='utf8', compresslevel=1)
            initial = dict(captured[slot], input_audit=None)
            if initial['frame'] != 0 or world.context[slot]['match_ordinal'] != ordinal:
                raise RuntimeError('Fresh match frame zero required')
            trace.write(json.dumps(initial, separators=(',', ':'))+'\n')
            prefixes = [TeacherPrefix(args.observation_interval) for _ in range(2)]
            reference_prefixes = ([TeacherPrefix(4) for _ in range(2)]
                                  if args.observation_interval == 2 else None)
            for player, prefix in enumerate(prefixes):
                prefix.observe(world.observations[slot][AGENTS[player]], initial['segment'])
                if reference_prefixes is not None:
                    reference_prefixes[player].observe(
                        world.observations[slot][AGENTS[player]], initial['segment'])
            return folder
        folder = start_capture(0)
        report['status'] = 'RUNNING'
        atomic_json(out/'report.json', report)
        previous_god_commands = 0
        while len(world.games) < len(indices) or (dynamic and slot not in raw.retire):
            _, _, dones, _ = raw.step(np.asarray([0], dtype=np.int64))
            if not dones[0]:
                continue
            ordinal = len(world.games)-1
            trace.close()
            trace = None
            for player, prefix in enumerate(prefixes):
                prefix.save(folder/f'causal-seat{player}.npz', full_match=True,
                            safety_horizon=SAFETY_FRAMES)
                if reference_prefixes is not None:
                    reference_prefixes[player].save(
                        folder/f'causal-seat{player}-4f.npz', full_match=True,
                        safety_horizon=SAFETY_FRAMES)
            record = world.games[-1]
            if ordinal not in ended_actors or record['context']['world_seed'] != seed_for(indices[ordinal]):
                raise RuntimeError('Missing terminal actor or seed mismatch')
            rounds = record['rounds']
            if not rounds or len(rounds) > 3 or any(not 1 <= r['duration_frames'] <= ROUND_LIMIT for r in rounds):
                raise RuntimeError('Invalid native round survival accounting')
            report['games'].append(dict(index=indices[ordinal], world_seed=seed_for(indices[ordinal]),
                teacher_seat=seat, god_commands=wrapper.commands-previous_god_commands, record=record,
                passive_telemetry=ended_actors.pop(ordinal), raw_files={
                    file.name:sha(file) for file in folder.iterdir() if file.is_file()}))
            previous_god_commands = wrapper.commands
            report['completed'] = len(report['games'])
            report['native_forfeits'] = len(batch.forfeits)
            report['resets'] = list(world.resets)
            atomic_json(out/'report.json', report)
            if dynamic:
                finish(args.queue_db, indices[ordinal])
            print(json.dumps(dict(index=indices[ordinal], completed=report['completed'],
                rounds=[dict(frames=r['duration_frames'], reason=r['reason'],
                             winner=r['winner']) for r in rounds])), flush=True)
            if slot not in raw.retire and len(world.games) < len(indices):
                if (out.parent/'STOP').exists():
                    report['status'] = 'STOPPED'
                    break
                folder = start_capture(len(world.games))
        if wrapper.commands != commands[0]:
            raise RuntimeError('Terminal count or God command count mismatch')
        if len(world.games) == len(indices):
            report['status'] = 'PASS'
        elif report['status'] != 'STOPPED':
            raise RuntimeError('Incomplete worker quota without explicit stop')
    except BaseException:
        report['status'] = 'FAILED'
        report['error'] = traceback.format_exc()
        raise
    finally:
        if 'trace' in locals() and trace is not None:
            trace.close()
        if batch is not None:
            batch.close()
        report['native_closed'] = batch is None or not batch.processes
        report['dll_restored'] = (game/'modules/SokuRLBridge/SokuRLBridge.dll').is_file() and sha(
            game/'modules/SokuRLBridge/SokuRLBridge.dll') == args.bridge_sha
        report['finished'] = time.time()
        atomic_json(out/'report.json', report)
        for name, old in old_env.items():
            if old is None: os.environ.pop(name, None)
            else: os.environ[name] = old


if __name__ == '__main__':
    main()
