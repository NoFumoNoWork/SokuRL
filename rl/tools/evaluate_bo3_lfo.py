"""Compare two frozen policies on matched BO3 pairs."""

import argparse
import json
import os
from pathlib import Path
import traceback
from dataclasses import replace

from train_bo3_cards import DEFAULT_ENV, check, sha


def run(args):
    import numpy as np
    import psutil
    import torch
    from omegaconf import OmegaConf
    from bo3_native_smoke import reopen_private_game
    from event_bc import package
    from game_runtime.startup import configure_game
    from soku_rl.env.hisouten_env import EpisodeConfig
    from soku_rl.env.wrappers.learning import LearningConfig, LearningInterface
    from soku_rl.rl.bo3_training_env import BO3Vec, BO3World, LANES, native_batch, retire_lanes
    from soku_rl.rl.card_hand_residual import CardHandResidual, FrozenAction63WithCards, confirmed_card_history
    from soku_rl.rl.card_use_accounting import CardUseAccounting
    from soku_rl.rl.cross_teaching import OriginalGodPolicy
    from soku_rl.rl.danger_contract import FIGHTER_WIDTH
    from soku_rl.rl.factual65_policy import Action65View, CardFactualPPO
    from soku_rl.rl.factual_history_ppo import FactualHistoryPPO, FactualHistoryView
    from soku_rl.rl.fast_rollout import fast_runtime
    from soku_rl.rl.passive_opponents import PassiveOpponent
    from soku_rl.rl.source_stream import atomic_json
    from train_factual_history_bc import pin_sources

    out, game = args.output.resolve(), args.prepared_game.resolve()
    p_root = Path('P:/SokuRL').resolve()
    if out.exists() or not all(p.is_relative_to(p_root) for p in (out, game)):
        raise ValueError('Fresh output and private game on P required')
    if any((p.info['name'] or '').lower() == 'th123.exe' for p in psutil.process_iter(['name'])):
        raise RuntimeError('Frozen evaluation requires released native resources')
    check(game/'modules/SokuRLBridge/SokuRLBridge.dll', args.bridge_sha)
    checkpoints = {'baseline': args.baseline.resolve(), 'lfo': args.candidate.resolve()}
    source_hashes = {name: sha(path) for name, path in checkpoints.items()}
    residual_path = args.candidate_hand_residual
    if residual_path is not None:
        residual_path = residual_path.resolve()
        residual_sha = sha(residual_path)
    if len(set(source_hashes.values())) != 2:
        raise ValueError('Distinct baseline and candidate checkpoints required')
    torch.set_num_threads(1)
    out.mkdir(parents=True)
    report = dict(schema='bo3_lfo_frozen_pairs_v1', status='PREPARING', pid=os.getpid(), seed=args.seed,
                  ppo_updates=0, lfo_updates=0, match_quota=4, rounds_limit=7200,
                  checkpoints={name: dict(path=str(path), sha256=source_hashes[name])
                               for name, path in checkpoints.items()}, arms={})
    if residual_path is not None:
        report['candidate_hand_residual'] = dict(path=str(residual_path), sha256=residual_sha)
    atomic_json(out/'report.json', report)
    config = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    episode = replace(EpisodeConfig.from_dict(config['episode']), max_frames=31600, combat_reward=None)
    learning = replace(LearningConfig(**config['wrappers']), health_potential_scale=0.)
    interface = LearningInterface(episode, learning)
    scripts = package(args.config)
    settings = dict(SOKURL_GAME_DIR=game, SOKURL_TRAINING_BO3=1, SOKURL_FRESH_RESET=1,
                    SOKURL_HUMAN_MATCH=0, SOKURL_NATIVE_INPUT_COUNTERS=1, SOKURL_IDLE_WAIT=1,
                    SOKURL_MUTE_AUDIO=1, SOKURL_COMBAT_EVENTS=1, SOKURL_COMBAT_PROVENANCE_V10=1,
                    SOKURL_ANIMATION_PLAYERS_ONLY=1, SOKURL_COMPACT_OBSERVATION=0, SOKURL_WEATHER_HP_AUDIT=1)
    for key in ('SOKURL_FAST_RESET_PROVIDER', 'SOKURL_FIXED_WEATHER', 'SOKURL_ISOLATED_GAME_ROOT'):
        settings[key] = None
    old_env = {key: os.environ.get(key) for key in settings}
    for key, value in settings.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(value)
    world = batch = None
    card_books = {}

    def hook(slot, raw, timestep, step):
        frame = int(raw.frameId)
        if frame == 0:
            card_books[slot] = CardUseAccounting(LANES[slot][1], int(raw.segmentId))
        details = timestep.diagnostics
        card_books[slot].observe(frame, details['shared_native_context'][0].players,
                                 details.get('native_combat_events'), complete='native_combat_events' in details)
        world.card_counts[slot] = card_books[slot].summary()

    def select(policy, row, state, start, rng, used=None):
        kwargs = {} if used is None else dict(used=torch.from_numpy(used))
        with torch.no_grad():
            dist, state = policy.get_distribution(torch.as_tensor(row[None]), state, torch.tensor([float(start)]),
                                                  **kwargs)
        probabilities = dist.distribution.probs[0].numpy().astype(np.float64)
        # A separate identical stream per paired lane. The uniform draw is not
        # affected by the relative completion time of the other match.
        action = int(np.searchsorted(np.cumsum(probabilities/probabilities.sum()), rng.random(), side='right'))
        return min(action, 64), state

    try:
        reopen_private_game(game, out)
        configure_game(str(game))
        pins = pin_sources(out)
        with fast_runtime():
            for name, checkpoint in checkpoints.items():
                use_residual = name == 'lfo' and residual_path is not None
                model_class = FactualHistoryPPO if use_residual else CardFactualPPO
                model = model_class.load(checkpoint, device='cpu')
                model.policy.eval()
                policy = model.policy
                if use_residual:
                    residual = CardHandResidual()
                    residual.load_state_dict(torch.load(residual_path, map_location='cpu', weights_only=True))
                    policy = FrozenAction63WithCards(policy, residual.eval())
                counters = (model.num_timesteps, model._n_updates)
                batch = native_batch(7200, frame_hook=hook)
                batch.fresh_reset, batch.cards_disabled, batch.fixed_weather = True, False, 'clear'
                batch.configure_observation(episode.backend_observation())
                world = BO3World(batch, episode, interface, dict(
                    MarisaGod=OriginalGodPolicy(scripts, '01_marisa_main.ai'),
                    MarisaPassive=PassiveOpponent('evasive_keepaway')), args.seed, 1)
                raw = BO3Vec(world, slots=(0, 3))
                view = FactualHistoryView(Action65View(raw, interface, scripts))
                obs = view.reset()
                states = {slot: tuple(torch.zeros(1, 1, 256) for _ in range(2)) for slot in raw.slots}
                rngs = {slot: np.random.default_rng(np.random.SeedSequence([args.seed, slot, 78])) for slot in raw.slots}
                attempts = {slot: [0, 0] for slot in raw.slots}
                starts = np.ones(len(raw.slots), dtype=bool)
                report['status'] = 'EVALUATING'
                report['arm'] = name
                info = report['arms'][name] = dict(games=world.games, lanes=world.context, attempts=attempts,
                                                  native_pids=[p.pid for p in batch.processes.values()])
                atomic_json(out/'report.json', report)
                for step in range(7901):
                    actions = []
                    for index, slot in enumerate(raw.slots):
                        used = None
                        if use_residual:
                            book = card_books[slot]
                            frame = int(obs[index, 8 + 2 * FIGHTER_WIDTH])
                            if book.frame != frame or not book.available[book.student_seat]:
                                raise RuntimeError('Confirmed-card history is unavailable for this decision')
                            used = confirmed_card_history(book.records, seat=book.student_seat, frames=[frame])
                        action, states[slot] = select(policy, obs[index], states[slot], starts[index], rngs[slot], used)
                        actions.append(action)
                        if action in (63, 64):
                            attempts[slot][action-63] += 1
                    obs, _, starts, _ = view.step(np.asarray(actions))
                    if raw.retire:
                        class History:
                            histories = [None]*len(raw.slots)
                        retained = retire_lanes(view, History(), model, obs, starts)
                        if retained is None:
                            break
                        obs, starts = retained
                    if step % 128 == 0:
                        info['frames'] = {slot: world.episodes[slot].frame for slot in raw.slots}
                        atomic_json(out/'report.json', report)
                if len(world.games) != 2 or counters != (model.num_timesteps, model._n_updates):
                    raise RuntimeError('Exact frozen evaluation budget failed')
                batch.close()
                info['complete'] = True
                atomic_json(out/'report.json', report)
        for relative, digest in pins.items():
            check(Path(__file__).resolve().parents[2]/relative, digest)
        if residual_path is not None:
            check(residual_path, residual_sha)
        if report['arms']['baseline']['lanes'] != report['arms']['lfo']['lanes']:
            raise RuntimeError('Frozen pairing identities diverged')
        report['status'] = 'PASS'
    except BaseException:
        report.update(status='FAILED', error=traceback.format_exc())
        raise
    finally:
        try:
            if batch:
                batch.close()
            report['native_closed'] = batch is None or not batch.processes
            report['source_unchanged'] = all(sha(path) == source_hashes[name] for name, path in checkpoints.items())
        finally:
            for key, value in old_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            atomic_json(out/'report.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('baseline', 'candidate', 'output', 'prepared-game'):
        parser.add_argument(f'--{field}', type=Path, required=True)
    parser.add_argument('--bridge-sha', required=True)
    parser.add_argument('--config', type=Path, default=DEFAULT_ENV)
    parser.add_argument('--seed', type=int, default=2026111217)
    parser.add_argument('--candidate-hand-residual', type=Path,
                        help='Load a separate card head over a factual Action63 candidate')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
