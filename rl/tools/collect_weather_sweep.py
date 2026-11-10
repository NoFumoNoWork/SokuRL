"""Capture fixed-weather native KOs sequentially in one private runtime."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace

from omegaconf import OmegaConf
from sokurl_platform.bridge_shared import FIXED_WEATHER_IDS, WEATHER_TYPHOON
from soku_rl.rl.settlement_labels import sha256
from soku_rl.rl.source_stream import atomic_json
from soku_rl.policy.god.command_intents import SourceCommandCompiler
from audit_weather_settlement import audit, proven_creator_sites
from collect_pool_ko import one_game
from event_bc import package, private_game
from runtime_storage import STORAGE_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--template', type=Path, required=True)
    parser.add_argument('--bridge', type=Path, required=True)
    parser.add_argument('--creator-proof', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--start-index', type=int, default=0,
                        help='First original schedule index; keeps the original seeds')
    parser.add_argument('--indices', nargs='+', type=int,
                        help='Retest only these original schedule indices')
    parser.add_argument('--typhoon-games', type=int,
                        help='Capture a fresh batch of fixed-Typhoon matches')
    parser.add_argument('--seed', type=int, default=202611071)
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to((STORAGE_ROOT/'runs').resolve()):
        raise ValueError('Use a fresh output directory on P storage')
    requested = ['typhoon', 'typhoon'] + [
        name for name, number in FIXED_WEATHER_IDS.items()
        if not name.startswith('fixed_') and number != WEATHER_TYPHOON
    ]
    if args.typhoon_games is not None:
        if not 1 <= args.typhoon_games <= 1000 or args.start_index or args.indices is not None:
            parser.error('--typhoon-games requires 1..1000 games and a fresh schedule')
        requested = ['typhoon'] * args.typhoon_games
    if not 0 <= args.seed <= 0xFFFFFFFE - (len(requested) - 1) * 1009:
        parser.error('--seed and the schedule must fit the native seed range')
    if not 0 <= args.start_index < len(requested):
        parser.error('--start-index must refer to an existing schedule entry')
    indices = args.indices if args.indices is not None else list(range(args.start_index, len(requested)))
    if len(set(indices)) != len(indices) or any(not 0 <= index < len(requested) for index in indices):
        parser.error('--indices must be unique original schedule entries')
    out.mkdir()
    game = out/'game'
    report = dict(status='PREPARING', pid=os.getpid(), requested=requested, games=[],
                  start_index=args.start_index, indices=indices, failures=[], seed=args.seed,
                  bridge_sha256=sha256(args.bridge), provenance='existing V10')
    atomic_json(out/'report.json', report)
    try:
        private_game(args.template, game, bridge=args.bridge)
        dll = game/'modules/SokuRLBridge/SokuRLBridge.dll'
        baseline = sha256(dll)
        os.environ['SOKURL_COMBAT_PROVENANCE_V10'] = '1'
        os.environ['SOKURL_WEATHER_HP_AUDIT'] = '1'
        cfg = OmegaConf.load(args.config)
        sites = proven_creator_sites(args.creator_proof)
        compiler = SourceCommandCompiler(package(args.config))
        for index in indices:
            weather = requested[index]
            config = out/f'{weather}.yaml'
            cfg.runtime.fixed_weather = weather
            cfg.runtime.fresh_reset = False
            OmegaConf.save(cfg, config)
            report.update(status='SAMPLING', current_index=index, current_weather=weather)
            atomic_json(out/'report.json', report)
            capture = out/f'game-{index:02}-{weather}'
            try:
                result = one_game(SimpleNamespace(
                    config=config, output=capture, game_directory=game,
                    index_mode='actual', seed=args.seed, game_index=index, export_bc_features=True,
                    game_prefix=(f'marisa-mirror-typhoon-{args.seed}' if args.typhoon_games is not None
                                 else 'marisa-mirror')))
                annotation = audit(capture, compiler, sites)
                atomic_json(capture/'weather-settlement.json', annotation)
                report['games'].append(dict(result, capture=str(capture), fixed_weather=weather,
                                            annotation_status=annotation['status'],
                                            annotation_errors=len(annotation['errors'])))
            except Exception as error:
                report['failures'].append(dict(index=index, fixed_weather=weather,
                                               capture=str(capture), error=repr(error)))
                if 'DInput-Error' in str(error) or 'DSound-Error' in str(error):
                    raise
            finally:
                report['dll_restored'] = sha256(dll) == baseline
                if not report['dll_restored']:
                    raise RuntimeError('Private Bridge restoration mismatch')
                atomic_json(out/'report.json', report)
        report['status'] = ('PASS' if not report['failures'] and
                            all(g['annotation_status'] == 'PASS' for g in report['games'])
                            else 'COMPLETE_WITH_ANNOTATION_GAPS')
    except Exception as error:
        report.update(status='BLOCKED', error=repr(error))
        raise
    finally:
        atomic_json(out/'report.json', report)


if __name__ == '__main__':
    main()
