"""Frozen four-lane native BO3 pairing for original and migrated PPO5000."""

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import psutil
import torch
from omegaconf import OmegaConf

from event_bc import package, private_game
from game_runtime.startup import configure_game
from soku_rl.env.hisouten_env import EpisodeConfig
from soku_rl.env.wrappers.learning import LearningConfig, LearningInterface
from soku_rl.rl.action63 import Action63View
from soku_rl.rl.bo3_training_env import BO3Vec, BO3World, native_batch, retire_lanes
from soku_rl.rl.card_hand_residual import FrozenAction63WithRecurrentCards, RecurrentCardResidual, confirmed_card_history
from soku_rl.rl.card_use_accounting import CardUseAccounting
from soku_rl.rl.cross_teaching import OriginalGodPolicy
from soku_rl.rl.danger_contract import FIGHTER_WIDTH
from soku_rl.rl.factual65_policy import Action65View
from soku_rl.rl.factual_history_ppo import FactualHistoryPPO, FactualHistoryView
from soku_rl.rl.factual_no_attention import NoAttentionPPO
from soku_rl.rl.fast_rollout import fast_runtime
from soku_rl.rl.source_stream import atomic_json
from train_bo3_cards import DEFAULT_ENV


ROOT = Path(__file__).resolve().parents[2]
LANES = (('MarisaGod', 0), ('MarisaGod', 1), ('MarisaGod', 0), ('MarisaGod', 1))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def evaluation_arms(args, original, migrated):
    if args.card_bc_report is not None:
        if args.reference is None or args.training_report is not None or args.holdout_export is not None:
            raise ValueError('Card BC needs the fixed native reference without unrelated PPO evaluation options')
        training = json.loads(args.card_bc_report.read_bytes())
        reference = json.loads(args.reference.read_bytes())
        checkpoint = training['checkpoint']
        path = Path(checkpoint['path'])
        if (training['status'] != 'COMPLETE' or training['inputs'].get(str(original.resolve())) != sha(original)
                or sha(path) != checkpoint['sha256'] or reference['status'] != 'COMPLETE'
                or not reference['native_closed'] or not reference['bridge_verified']
                or len(reference['arms']['original']['games']) != 8):
            raise ValueError('Card BC weights or native reference differ from the completed receipts')
        return reference['seed'], {'original': reference['arms']['original']}, [('card_bc', FactualHistoryPPO, path)]
    if args.training_report is None and args.reference is None:
        return args.seed, {}, [('original', FactualHistoryPPO, original), ('pooled', NoAttentionPPO, migrated)]
    if args.training_report is None or args.reference is None:
        raise ValueError('Final checkpoint evaluation requires both training and reference receipts')
    training = json.loads(args.training_report.read_bytes())
    reference = json.loads(args.reference.read_bytes())
    if (training['status'] != 'COMPLETE' or training['target'] not in (400, 800)
            or len(training['games']) != training['target'] or training['bc_updates'] != 0
            or not training['native_closed'] or not training['bridge_verified']):
        raise ValueError('Final checkpoint evaluation requires a completed pure PPO stage')
    if (training['inputs']['pair'] != sha(args.reference)
            or training['inputs']['migration'] != sha(args.migration)
            or training['inputs']['bridge'] != args.bridge_sha
            or training['inputs']['env'] != sha(DEFAULT_ENV)
            or reference['status'] != 'COMPLETE' or not reference['native_closed'] or not reference['bridge_verified']
            or len(reference['arms']['original']['games']) != 8):
        raise ValueError('Reference evaluation must match the original PPO stage inputs')
    receipt = training['checkpoint']
    if receipt['completed'] != training['target'] or sha(receipt['path']) != receipt['sha256']:
        raise ValueError('Final checkpoint ledger changed')
    checkpoint = json.loads(Path(receipt['path']).read_bytes())
    path = Path(checkpoint['model'])
    if checkpoint['games'] != training['games'] or sha(path) != checkpoint['model_sha256']:
        raise ValueError('Final checkpoint model or match ledger changed')
    return reference['seed'], {'original': reference['arms']['original']}, [('trained', NoAttentionPPO, path)]


def offline_comparison(export, migration, original, trained):
    from calibrate_no_attention_ppo import compare

    index = export/'report.json'
    archive = json.loads(index.read_bytes())
    seeds = set(migration['seeds']['validation'])
    rows = [row for row in archive['sources'] if row['split'] == 'validation' and row['seed'] in seeds]
    if archive['status'] != 'COMPLETE' or {row['seed'] for row in rows} != seeds or len(rows) != len(seeds):
        raise ValueError('Require the original migration holdout seeds')
    baseline = FactualHistoryPPO.load(original, device='cpu').policy
    final = NoAttentionPPO.load(trained, device='cpu').policy
    baseline.set_training_mode(False)
    final.set_training_mode(False)
    return dict(dataset_sha256=sha(index), seeds=sorted(seeds), **compare(baseline, final, rows, export))


def run(args):
    if not args.output.resolve().is_relative_to(Path('P:/SokuRL/runs').resolve()):
        raise ValueError('Private native evaluation requires project P storage')
    if any((p.info['name'] or '').lower() == 'th123.exe' for p in psutil.process_iter(['name'])):
        raise RuntimeError('Existing native game resources are occupied')
    migration = json.loads(args.migration.read_bytes())
    original, migrated = Path(migration['source']), Path(migration['checkpoint'])
    if (migration['status'] != 'COMPLETE' or sha(original) != migration['source_sha256']
            or sha(migrated) != migration['checkpoint_sha256'] or sha(args.bridge) != args.bridge_sha):
        raise ValueError('Checkpoint or native bridge does not match its verified receipt')
    seed, prior_arms, arms = evaluation_arms(args, original, migrated)

    out = args.output.resolve()
    out.mkdir()
    game = out/'game'
    config = OmegaConf.to_container(OmegaConf.load(DEFAULT_ENV), resolve=True)
    episode = replace(EpisodeConfig.from_dict(config['episode']), max_frames=50000, combat_reward=None)
    interface = LearningInterface(episode, replace(LearningConfig(**config['wrappers']), health_potential_scale=0.))
    scripts = package(DEFAULT_ENV)
    os.environ.update(SOKURL_GAME_DIR=str(game), SOKURL_TRAINING_BO3='1', SOKURL_FRESH_RESET='1',
                      SOKURL_HUMAN_MATCH='0', SOKURL_IDLE_WAIT='1', SOKURL_MUTE_AUDIO='1',
                      SOKURL_NATIVE_INPUT_COUNTERS='1', SOKURL_ANIMATION_PLAYERS_ONLY='1')
    for key in ('SOKURL_FAST_RESET_PROVIDER', 'SOKURL_FIXED_WEATHER', 'SOKURL_ISOLATED_GAME_ROOT',
                'SOKURL_COMBAT_EVENTS', 'SOKURL_COMBAT_PROVENANCE_V10'):
        os.environ.pop(key, None)
    if args.card_bc_report is not None:
        os.environ.update(SOKURL_COMBAT_EVENTS='1', SOKURL_COMBAT_PROVENANCE_V10='1', SOKURL_WEATHER_HP_AUDIT='1')
    path = out/'report.json'
    report = dict(status='PREPARING', seed=seed, arms=prior_arms, optimizer_steps=0, matches_per_lane=2)
    if args.reference:
        report['original_reference'] = dict(path=str(args.reference), sha256=sha(args.reference))
    atomic_json(path, report)
    torch.set_num_threads(1)
    batch = None
    try:
        if args.holdout_export is not None:
            report['offline'] = offline_comparison(args.holdout_export, migration, original, arms[-1][2])
            atomic_json(path, report)
        private_game(ROOT/'rl/runs/post-reboot-startup-20261101/game', game, bridge=args.bridge)
        configure_game(str(game))
        report['status'] = 'RUNNING'
        with fast_runtime(), torch.inference_mode():
            for name, cls, model_path in arms:
                model_digest = sha(model_path)
                use_cards = name == 'card_bc'
                model = cls.load(original if use_cards else model_path, device='cpu')
                policy = model.policy
                policy.set_training_mode(False)
                counters = model.num_timesteps, model._n_updates
                books = {}

                def account(slot, native, timestep, step):
                    seat = LANES[slot][1]
                    frame = int(native.frameId)
                    if frame == 0:
                        books[slot] = CardUseAccounting(seat, int(native.segmentId))
                    details = timestep.diagnostics
                    books[slot].observe(frame, details['shared_native_context'][0].players,
                                        details.get('native_combat_events'), complete='native_combat_events' in details)
                    if step.terminated:
                        world.card_counts[slot] = books[slot].summary()

                if use_cards:
                    head = RecurrentCardResidual(policy)
                    head.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True)['head'])
                    policy = FrozenAction63WithRecurrentCards(policy, head.eval())
                batch = native_batch(None, lanes=LANES, allow_terminal_double_ko=True,
                                     frame_hook=account if use_cards else None)
                batch.fresh_reset, batch.cards_disabled, batch.fixed_weather = True, False, None
                batch.configure_observation(episode.backend_observation())
                world = BO3World(batch, episode, interface, {'MarisaGod': OriginalGodPolicy(scripts, '01_marisa_main.ai')},
                                 seed, 2, lanes=LANES)
                raw = BO3Vec(world)
                view_type = Action65View if use_cards else Action63View
                view = FactualHistoryView(view_type(raw, interface, scripts))
                obs = view.reset()
                starts = np.ones(4, dtype=bool)
                states = {i: tuple(torch.zeros(model.policy.lstm_hidden_state_shape) for _ in range(2)) for i in range(4)}
                if use_cards:
                    states = {slot: (state, None) for slot, state in states.items()}
                rngs = {i: np.random.default_rng(np.random.SeedSequence([seed, i, 167])) for i in range(4)}
                history = type('RetirementHistory', (), {})()
                history.histories = [None]*4
                arm = dict(games=world.games, resets=world.resets, policy_seconds=0.,
                           checkpoint=str(model_path), checkpoint_sha256=model_digest)
                if use_cards:
                    arm['card_attempts'] = dict(change=0, use=0)
                report['arms'][name] = arm
                atomic_json(path, report)
                wall = time.perf_counter()
                steps = 0
                while raw.slots:
                    actions = []
                    before = time.perf_counter()
                    for i, slot in enumerate(raw.slots):
                        arguments = (torch.from_numpy(obs[i:i+1]), states[slot], torch.tensor([float(starts[i])]))
                        if use_cards:
                            book = books[slot]
                            frame = int(obs[i, 8 + 2 * FIGHTER_WIDTH])
                            if book.frame != frame or not book.available[book.student_seat]:
                                raise RuntimeError('Card history is incomplete at the learner decision')
                            used = confirmed_card_history(book.records, seat=book.student_seat, frames=[frame])
                            arguments += (torch.from_numpy(used),)
                        dist, states[slot] = policy.get_distribution(*arguments)
                        probabilities = dist.distribution.probs[0].numpy().astype(np.float64)
                        action = np.searchsorted(np.cumsum(probabilities/probabilities.sum()), rngs[slot].random(), side='right')
                        action = min(int(action), len(probabilities)-1)
                        actions.append(action)
                        if use_cards and action >= 63:
                            arm['card_attempts']['change' if action == 63 else 'use'] += 1
                    arm['policy_seconds'] += time.perf_counter()-before
                    completed = len(world.games)
                    obs, _, starts, _ = view.step(np.asarray(actions))
                    steps += 1
                    if len(world.games) != completed or steps % 256 == 0:
                        arm['frames'] = {slot: world.episodes[slot].frame for slot in raw.slots}
                        atomic_json(path, report)
                    if raw.retire:
                        retained = retire_lanes(view, history, model, obs, starts)
                        if retained is None:
                            break
                        obs, starts = retained
                arm['wall_seconds'] = time.perf_counter()-wall
                if len(world.games) != 8 or len(world.resets) != 8 or any(
                        not row['same_pid'] for row in world.resets if row['match_ordinal'] > 0):
                    raise RuntimeError('Did not verify two full BO3s per lane and same-process reset')
                if counters != (model.num_timesteps, model._n_updates) or sha(model_path) != model_digest:
                    raise RuntimeError('Frozen evaluation checkpoint or counters changed')
                batch.close()
                atomic_json(path, report)
        contexts = [sorted((g['lane_id'], g['context']['match_ordinal'], g['context']['world_seed'],
                            g['context']['opponent_seed']) for g in arm['games']) for arm in report['arms'].values()]
        if contexts[0] != contexts[1]:
            raise RuntimeError('Native evaluation arms did not match initial identities')
        report['status'] = 'COMPLETE'
    except BaseException:
        report.update(status='FAILED', error=traceback.format_exc())
        raise
    finally:
        if batch is not None:
            batch.close()
        report['native_closed'] = batch is None or not batch.processes
        dll = game/'modules/SokuRLBridge/SokuRLBridge.dll'
        report['bridge_verified'] = dll.is_file() and sha(dll) == args.bridge_sha
        atomic_json(path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('migration', 'bridge', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--bridge-sha', required=True)
    parser.add_argument('--seed', type=int, default=2026111717)
    parser.add_argument('--training-report', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--card-bc-report', type=Path, help='Evaluate the completed E/F head on original PPO5000')
    parser.add_argument('--holdout-export', type=Path, help='Also compare on the original migration holdout')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
