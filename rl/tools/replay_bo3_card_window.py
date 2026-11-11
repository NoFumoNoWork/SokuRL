"""Replay one observed spell setup and test exact 4F student F pulses."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import traceback

from prepare_bo3_lfo import checked_file, json_rows
from train_bo3_cards import DEFAULT_ENV, check, sha


def player_facts(players):
    names = ('char', 'x', 'y', 'hp', 'act', 'frame', 'hitstop', 'spell', 'cards', 'skills')
    return [{key: list(p[key]) if key in ('cards', 'skills') else p[key]
             for key in names} for p in players]


def run(args):
    import psutil
    from omegaconf import OmegaConf
    from bo3_native_smoke import reopen_private_game
    from game_runtime.startup import configure_game
    from soku_rl.env.encoding import Decision
    from soku_rl.env.hisouten_env import EpisodeConfig
    from soku_rl.rl.bo3_training_env import native_batch
    from soku_rl.rl.card_use_accounting import CardUseAccounting
    from soku_rl.rl.fast_rollout import fast_runtime
    from soku_rl.rl.source_stream import atomic_json

    source = json.loads((args.collection/'report.json').read_text(encoding='utf-8'))
    if source['mode'] != 'teacher' or source['bridge_sha256'] != args.bridge_sha:
        raise ValueError('Replay must use the same native collector contract and Bridge')
    trial, = [t for t in source['trials'] if t['seed'] == args.seed and t['status'] == 'COLLECTED']
    evidence, = [e for e in trial['card_evidence']['card_use_evidence']
                 if e['seat'] == args.seat and e['frame'] == args.activation and e['kind'] == 'battle_spell']
    if not (0 <= args.start <= args.activation < args.end <= min(7199, trial['frames'])):
        raise ValueError('Bounded recorded setup within one round required')
    if len(set(args.pulses)) != len(args.pulses) or not 1 <= len(args.pulses) <= 2 or any(
            p % 4 or not args.start <= p < args.activation for p in args.pulses):
        raise ValueError('One or two explicit 4F decision points in the observed window required')
    for game in psutil.process_iter(['name']):
        if (game.info['name'] or '').lower() == 'th123.exe':
            raise RuntimeError('Replay requires exclusive native game resources')
    out, game = args.output.resolve(), args.prepared_game.resolve()
    p_root = Path('P:/SokuRL').resolve()
    if out.exists() or not all(p.is_relative_to(p_root) for p in (out, game)):
        raise ValueError('Fresh output and private prepared game on P required')
    check(game/'modules/SokuRLBridge/SokuRLBridge.dll', args.bridge_sha)
    recorded = list(json_rows(checked_file(trial, 'observations.jsonl', 'sidecar_files')))[:args.end+1]
    audit = list(json_rows(checked_file(trial, 'audit-inputs.jsonl', 'sidecar_files')))[:args.end]
    if len(audit) != args.end or len(recorded) != args.end+1:
        raise ValueError('Incomplete replay window')
    if any(row['frame'] != i or not all(row['card_transport_matches']) for i,row in enumerate(audit)):
        raise ValueError('Recorded key transport is not verified')

    names = ['original', 'no_f', *[f'pulse_{p}' for p in args.pulses]]
    books = {}
    branch_facts = {}
    out.mkdir(parents=True)
    report = dict(status='PREPARING', seed=args.seed, world_seed=trial['context']['world_seed'],
                  original_activation=evidence, collection_report_sha256=sha(args.collection/'report.json'),
                  native_updates=0, ppo_updates=0)
    atomic_json(out/'report.json', report)

    def hook(slot, raw, timestep, step):
        frame = int(raw.frameId)
        players = timestep.diagnostics['shared_native_context'][0].players
        facts = player_facts(players)
        if frame <= args.start or slot == 0:
            if facts != player_facts(recorded[frame]['players']):
                raise RuntimeError(f'Replay diverged at frame {frame}, {names[slot]}')
        if frame == 0:
            books[slot] = CardUseAccounting(args.seat, int(raw.segmentId))
        diagnostics = timestep.diagnostics
        books[slot].observe(frame, players, diagnostics.get('native_combat_events'),
                            complete='native_combat_events' in diagnostics)
        if frame >= args.start:
            branch_facts.setdefault(names[slot], []).append(dict(frame=frame, players=facts))

    with ExitStack() as stack:
        settings = dict(SOKURL_GAME_DIR=game, SOKURL_TRAINING_BO3=1, SOKURL_FRESH_RESET=1,
                        SOKURL_HUMAN_MATCH=0, SOKURL_NATIVE_INPUT_COUNTERS=1, SOKURL_IDLE_WAIT=1,
                        SOKURL_MUTE_AUDIO=1, SOKURL_COMBAT_EVENTS=1, SOKURL_COMBAT_PROVENANCE_V10=1,
                        SOKURL_ANIMATION_PLAYERS_ONLY=1, SOKURL_COMPACT_OBSERVATION=0,
                        SOKURL_WEATHER_HP_AUDIT=1)
        for key in ('SOKURL_FAST_RESET_PROVIDER', 'SOKURL_FIXED_WEATHER', 'SOKURL_ISOLATED_GAME_ROOT'):
            settings[key] = None

        def set_env(key, value):
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = str(value)

        for key, value in settings.items():
            stack.callback(set_env, key, os.environ.get(key))
            set_env(key, value)
        batch = None
        try:
            reopen_private_game(game, out)
            configure_game(str(game))
            batch = native_batch(7200, frame_hook=hook)
            batch.fresh_reset, batch.cards_disabled, batch.fixed_weather = True, False, 'clear'
            config = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
            batch.configure_observation(EpisodeConfig.from_dict(config['episode']).backend_observation())
            with fast_runtime():
                batch.reset_slots({slot: report['world_seed'] for slot in range(len(names))})
                report['status'] = 'REPLAYING'
                report['pids'] = [process.pid for process in batch.processes.values()]
                for frame, row in enumerate(audit):
                    commands = {}
                    for slot in range(len(names)):
                        keys = [list(values) for values in row['keys']]
                        if slot and frame >= args.start:
                            keys[args.seat][7] = 0
                            if slot >= 2 and frame == args.pulses[slot-2]:
                                keys[args.seat] = [0]*7 + [1]
                            elif slot >= 2 and frame == args.pulses[slot-2]+1:
                                keys[args.seat] = [0]*8
                        commands[slot] = tuple(Decision(tuple(keys[seat]), 'card_replay') for seat in (0, 1))
                    batch.step(commands)
                    if (frame+1) % 256 == 0:
                        report['frames'] = frame+1
                        atomic_json(out/'report.json', report)
            casts = {}
            for slot, name in enumerate(names):
                casts[name] = [e for e in books[slot].records if e['seat'] == args.seat
                               and e['card_id'] == evidence['card_id'] and e['frame'] >= args.start]
            if not any(e['frame'] == args.activation for e in casts['original']) or casts['no_f']:
                raise RuntimeError('Original/no-F control did not isolate the observed spell')
            report.update(status='PASS', casts=casts, frames=args.end,
                          executable_grid_pulses=[p for p in args.pulses if casts[f'pulse_{p}']])
            atomic_json(out/'window.json', branch_facts)
        except BaseException:
            report.update(status='FAILED', error=traceback.format_exc())
            raise
        finally:
            try:
                if batch:
                    batch.close()
                report['native_closed'] = batch is None or not batch.processes
            finally:
                report['private_dll_sha256'] = sha(game/'modules/SokuRLBridge/SokuRLBridge.dll')
                atomic_json(out/'report.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--seat', type=int, choices=(0, 1), required=True)
    parser.add_argument('--activation', type=int, required=True)
    parser.add_argument('--start', type=int, required=True)
    parser.add_argument('--end', type=int, required=True)
    parser.add_argument('--pulses', type=int, nargs='+', required=True)
    parser.add_argument('--bridge-sha', required=True)
    parser.add_argument('--prepared-game', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=DEFAULT_ENV)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
