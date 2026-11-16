"""Bounded pure PPO after the independent PPO5000 attention migration."""

import argparse
from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import psutil
import torch
from omegaconf import OmegaConf
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.logger import configure

from bo3_native_smoke import reopen_private_game
from evaluate_no_attention_bo3 import LANES, ROOT, sha
from event_bc import package, private_game
from game_runtime.startup import configure_game
from soku_rl.env.hisouten_env import EpisodeConfig
from soku_rl.env.wrappers.learning import LearningConfig, LearningInterface
from soku_rl.rl.action63 import Action63View
from soku_rl.rl.bo3_training_env import BO3Vec, BO3World, native_batch, retire_lanes
from soku_rl.rl.combat_branch_bc import ActualRecurrentHistory
from soku_rl.rl.cross_teaching import OriginalGodPolicy
from soku_rl.rl.factual_history_ppo import FactualHistoryView
from soku_rl.rl.factual_no_attention import NoAttentionPPO, NoAttentionPolicy
from soku_rl.rl.fast_rollout import fast_runtime
from soku_rl.rl.frame_decisions import NativeDurationCallback
from soku_rl.rl.source_stream import atomic_json
from train_bo3_cards import DEFAULT_ENV, rebind_rollout
from train_grounded_ppo import measure_update, restore_rng, rng_state


def read(path):
    return json.loads(Path(path).read_bytes())


def save(model, out, report):
    count = len(report['games'])
    suffix = f'{count:04d}-{model.num_timesteps}'
    target = out/f'checkpoint-{suffix}.zip'
    pending = out/f'checkpoint-{suffix}.pending.zip'
    model.save(pending)
    pending.replace(target)
    rng = out/f'rng-{suffix}.pt'
    temporary = rng.with_suffix('.pending.pt')
    torch.save(rng_state(), temporary)
    temporary.replace(rng)
    ledger = out/f'checkpoint-{suffix}.json'
    atomic_json(ledger, dict(games=report['games'], transitions=model.num_timesteps, updates=model._n_updates,
                             model=str(target), model_sha256=sha(target), rng=str(rng), rng_sha256=sha(rng)))
    report['checkpoint'] = dict(path=str(ledger), sha256=sha(ledger), completed=count)


class Audit(BaseCallback):
    def __init__(self, world, raw, stop, report):
        super().__init__()
        self.world, self.raw, self.stop, self.report = world, raw, stop, report
        self.started = dict.fromkeys(raw.slots, time.perf_counter())
        self.seen = len(world.games)

    def _on_rollout_start(self):
        self.actor_keep = []

    def _on_step(self):
        self.last_obs = self.locals['new_obs']
        self.last_dones = self.locals['dones']
        for action, info in zip(self.locals['actions'], self.locals['infos'], strict=True):
            if int(action) != info['decision_action'] or info['actor_source'] != 'student':
                raise RuntimeError('On-policy action provenance mismatch')
        self.actor_keep.append([not info['forced_input_continuation'] for info in self.locals['infos']])
        now = time.perf_counter()
        for match in self.world.games[self.seen:]:
            lane = match['lane_id']
            match['wall_seconds'] = now - self.started[lane]
            self.started[lane] = now
        self.seen = len(self.world.games)
        return not self.raw.retire and not self.stop.exists()

    def _on_rollout_end(self):
        # PPO5000 used ResponseCallback with apply_response_filter=False:
        # only forced input continuations are omitted from the Actor loss.
        buffer = self.model.rollout_buffer
        keep = np.asarray(self.actor_keep, dtype=np.float32)
        if not buffer.full or keep.shape != buffer.actor_keep.shape:
            raise RuntimeError('Invalid PPO5000 Actor eligibility mask')
        buffer.actor_keep[:] = keep
        buffer.credit_ready = True


def run(args):
    out = args.output.resolve()
    if not out.is_relative_to(Path('P:/SokuRL/runs').resolve()) or out.exists() != args.resume:
        raise ValueError('Use a fresh private P run, or explicitly resume the existing run')
    if any((p.info['name'] or '').lower() == 'th123.exe' for p in psutil.process_iter(['name'])):
        raise RuntimeError('Native game resources are occupied')
    migration, pair = read(args.migration), read(args.pair)
    if (migration['status'] != 'COMPLETE' or sha(migration['checkpoint']) != migration['checkpoint_sha256']
            or pair['status'] != 'COMPLETE' or not pair['native_closed'] or not pair['bridge_verified']
            or sha(args.bridge) != args.bridge_sha):
        raise ValueError('Require the verified migration, paired full matches and pinned Bridge')
    config = OmegaConf.to_container(OmegaConf.load(DEFAULT_ENV), resolve=True)
    episode = replace(EpisodeConfig.from_dict(config['episode']), max_frames=50000, combat_reward=None)
    interface = LearningInterface(episode, replace(LearningConfig(**config['wrappers']), health_potential_scale=0.))
    scripts = package(DEFAULT_ENV)
    game = out/'game'
    os.environ.update(SOKURL_GAME_DIR=str(game), SOKURL_TRAINING_BO3='1', SOKURL_FRESH_RESET='1',
                      SOKURL_HUMAN_MATCH='0', SOKURL_IDLE_WAIT='1', SOKURL_MUTE_AUDIO='1',
                      SOKURL_NATIVE_INPUT_COUNTERS='1', SOKURL_ANIMATION_PLAYERS_ONLY='1')
    for key in ('SOKURL_FAST_RESET_PROVIDER', 'SOKURL_FIXED_WEATHER', 'SOKURL_ISOLATED_GAME_ROOT',
                'SOKURL_COMBAT_EVENTS', 'SOKURL_COMBAT_PROVENANCE_V10'):
        os.environ.pop(key, None)

    report_path = out/'report.json'
    inputs = dict(migration=sha(args.migration), pair=sha(args.pair), bridge=args.bridge_sha,
                  seed=args.seed, env=sha(DEFAULT_ENV))
    report = dict(status='PREPARING', games=[], cycles=[], inputs=inputs, target=args.budget, bc_updates=0)
    model_path = migration['checkpoint']
    saved = None
    if args.resume:
        prior = read(report_path)
        if prior['inputs'] != inputs or sha(prior['checkpoint']['path']) != prior['checkpoint']['sha256']:
            raise ValueError('Resume inputs or checkpoint ledger changed')
        saved = read(prior['checkpoint']['path'])
        if sha(saved['model']) != saved['model_sha256'] or sha(saved['rng']) != saved['rng_sha256']:
            raise ValueError('Resume model or random state changed')
        report.update(games=saved['games'], checkpoint=prior['checkpoint'], cycles=prior['cycles'])
        model_path = saved['model']
    else:
        out.mkdir()
    completed = Counter(row['lane_id'] for row in report['games'])
    quota = args.budget//4
    lanes = [i for i in range(4) if completed[i] < quota]
    if not lanes or any(n > quota for n in completed.values()) or (out/'STOP').exists():
        raise ValueError('No outstanding authorized match budget or operator stop present')
    atomic_json(report_path, report)
    torch.set_num_threads(1)
    batch = None
    begin = time.perf_counter()
    try:
        if args.resume:
            reopen_private_game(game, out)
        else:
            private_game(ROOT/'rl/runs/post-reboot-startup-20261101/game', game, bridge=args.bridge)
        configure_game(str(game))
        batch = native_batch(None, lanes=LANES, allow_terminal_double_ko=True)
        batch.fresh_reset, batch.cards_disabled, batch.fixed_weather = True, False, None
        batch.configure_observation(episode.backend_observation())
        world = BO3World(batch, episode, interface, {'MarisaGod': OriginalGodPolicy(scripts, '01_marisa_main.ai')},
                         args.seed, quota, lanes=LANES)
        world.games = report['games']
        world.counts = [completed[i] for i in range(4)]
        raw = BO3Vec(world, slots=lanes)
        view = FactualHistoryView(Action63View(raw, interface, scripts))
        model = NoAttentionPPO.load(model_path, env=view, device='cpu')
        if saved:
            if (model.num_timesteps, model._n_updates) != (saved['transitions'], saved['updates']):
                raise ValueError('Resume model counters differ from its receipt')
            restore_rng(torch.load(saved['rng'], map_location='cpu', weights_only=False))
        model.set_logger(configure(str(out/'scalars'), ['csv']))
        history = ActualRecurrentHistory(replay_episode_state=NoAttentionPolicy.replay_episode_state)
        audit = Audit(world, raw, out/'STOP', report)
        callbacks = CallbackList([history, NativeDurationCallback(), audit])
        report['status'] = 'RUNNING'
        start_updates = model._n_updates
        report['setup_seconds'] = time.perf_counter()-begin
        with fast_runtime() as fast_counts:
            while len(world.games) < args.budget and not (out/'STOP').exists():
                wall = time.perf_counter()
                before = model._n_updates
                with measure_update(model) as timing:
                    model.learn(model.n_steps*view.num_envs, callback=callbacks, reset_num_timesteps=False,
                                log_interval=None)
                full = bool(model.rollout_buffer.full)
                if full != (model._n_updates > before):
                    raise RuntimeError('Unexpected update count for PPO rollout boundary')
                collect_seconds = time.perf_counter()-wall-timing['seconds']
                refreshed = time.perf_counter()
                if raw.retire:
                    retained = retire_lanes(view, history, model, audit.last_obs, audit.last_dones)
                    if retained is not None:
                        rebind_rollout(model, view, history, retained=retained)
                        if model.critic_gae_lambda is not None:
                            model.rollout_buffer.critic_gae_lambda = model.critic_gae_lambda
                elif full:
                    history.refresh(model)
                report['cycles'].append(dict(matches=len(world.games), updates=model._n_updates,
                                             transitions=model.num_timesteps, full=full,
                                             collect_seconds=collect_seconds, optimize_seconds=timing['seconds'],
                                             recurrent_refresh_seconds=time.perf_counter()-refreshed))
                report['resets'] = world.resets
                report['fast_runtime'] = fast_counts
                if 'checkpoint' not in report or report['checkpoint']['completed'] < len(world.games):
                    save(model, out, report)
                model.logger.dump(model.num_timesteps)
                atomic_json(report_path, report)
        report['status'] = 'STOPPED' if (out/'STOP').exists() else 'COMPLETE'
        if report['status'] == 'COMPLETE' and (world.counts != [quota]*4 or model._n_updates <= start_updates):
            raise RuntimeError('Native quota or actual PPO update check failed')
        save(model, out, report)
    except BaseException:
        report.update(status='FAILED', error=traceback.format_exc())
        raise
    finally:
        if batch is not None:
            batch.close()
        report['native_closed'] = batch is None or not batch.processes
        bridge = game/'modules/SokuRLBridge/SokuRLBridge.dll'
        report['bridge_verified'] = bridge.is_file() and sha(bridge) == args.bridge_sha
        atomic_json(report_path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('migration', 'pair', 'bridge', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--bridge-sha', required=True)
    parser.add_argument('--budget', type=int, choices=(400, 800), default=400)
    parser.add_argument('--seed', type=int, default=2026111727)
    parser.add_argument('--resume', action='store_true')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
