"""Bounded full-readout parity on top of Platform's existing cold/fresh test.

Run with an explicitly prepared private game and candidate DLL. No RL imports,
new addresses or inferred labels. The caller owns deployment and cleanup.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from sokurl_platform import sokurl, validate_fresh_reset as validation
from sokurl_platform.combat_capture import CombatCaptureClient
from sokurl_platform.memory import ProcessMemory
from sokurl_platform.current_reader import CurrentReader
from sokurl_platform.startup import configure_game


def observable(value):
    """Remove only process-relative addresses, retain every decoded game field."""
    if isinstance(value, dict):
        return {k: observable(v) for k, v in value.items() if k != 'address'}
    if isinstance(value, (tuple, list)):
        return [observable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('Nonfinite native field')
    return value


def run(args):
    import psutil
    game, out = args.game.resolve(), args.output.resolve()
    if out.exists() or not game.is_relative_to(Path('P:/SokuRL').resolve()):
        raise ValueError('Fresh output and owned P game required')
    out.mkdir(parents=True)
    os.environ.update(SOKURL_GAME_DIR=str(game), SOKURL_COMBAT_EVENTS='1', SOKURL_COMBAT_PROVENANCE_V10='1',
                      SOKURL_COMPACT_OBSERVATION='0', SOKURL_ANIMATION_PLAYERS_ONLY='1')
    configure_game(game)
    readers, contacts, references, counters = {}, {}, {}, Counter()
    resources, mismatches, owned_processes = [], [], []
    report = dict(status='RUNNING', characters=args.characters, workers=args.workers,
                  frames=args.frames, native_sample_stride=4, policy_updates=0,
                  scope='Common and character-specific current fields; future deck explicitly redacted; exercised moves only',
                  bridge_sha256=hashlib.sha256((game/'modules/SokuRLBridge/SokuRLBridge.dll').read_bytes()).hexdigest())
    launch, step = sokurl._launch_vs_group_from_title, validation.step_group

    def owned_launch(*pos, **kw):
        memory = psutil.virtual_memory()
        native = [p for p in psutil.process_iter(['name']) if (p.info['name'] or '').lower() == 'th123.exe']
        if len(native) + args.workers > 8 or memory.available < (2 + .65*args.workers)*1024**3:
            raise RuntimeError('RESOURCE_WAIT: retain2GiB RAM and at most8 native games')
        kw['cards_disabled'] = True
        processes = launch(*pos, **kw)
        owned_processes.extend(processes)
        resources.append(dict(time=time.time(), own_pids=[p.pid for p in processes],
                              total_native=len(native)+len(processes), free_bytes=psutil.virtual_memory().available))
        for p in processes:
            readers[p.pid] = CurrentReader(ProcessMemory(p.pid))
            contacts[p.pid] = CombatCaptureClient(p.pid)
        return processes

    def checked_step(clients, p1, p2, expected_frame, timeout=3.0):
        states = step(clients, p1, p2, expected_frame, timeout)
        for client, raw in zip(clients, states):
            events = contacts[client.pid].drain()
            counters.update('event:'+event['kind'] for event in events)
            if expected_frame % 4:
                continue
            native = readers[client.pid].observe(raw, client)[0]
            if tuple(p['char'] for p in native.players) != tuple(args.characters):
                raise AssertionError('Readout character/seat mismatch')
            value = observable(dict(world=native.world, players=native.players))
            counters['native_samples'] += 1
            for i, player in enumerate(native.players):
                counters[f'seat{i}:objects_seen'] += len(player['objects'])
                counters[f'seat{i}:action:{player["act"]}'] += 1
            key = (int(raw.randomSeed), expected_frame)
            if os.environ['SOKURL_FRESH_RESET'] == '0':
                if key in references and references[key] != value:
                    raise AssertionError('Independent cold references disagree')
                references[key] = value
            elif value != references[key]:
                mismatch = dict(seed=key[0], frame=key[1], pid=client.pid,
                                expected=references[key], actual=value)
                mismatches.append(mismatch)
                raise AssertionError(f'Full native observation differs after fresh reset at{key}')
        return states

    sokurl._launch_vs_group_from_title, validation.step_group = owned_launch, checked_step
    try:
        result = validation.run(args.workers, args.frames, 2, out/'raw-parity.json',
                                active_reset=True, immediate_input=True, characters=tuple(args.characters))
        report.update(status='PASS', raw_parity=result,
                      note='PASS does not cover unexercised skills, all card effects or all projectile ancestry')
    except BaseException:
        report.update(status='FAIL', error=traceback.format_exc())
        raise
    finally:
        sokurl._launch_vs_group_from_title, validation.step_group = launch, step
        for reader in readers.values():
            reader.close()
        for client in contacts.values():
            client.close()
        for process in owned_processes:
            if process.is_running():
                sokurl.shutdown(5, process.pid)
        report.update(counters=dict(counters), resources=resources, mismatches=mismatches)
        (out/'report.json').write_text(json.dumps(report, indent=2), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--characters', type=int, nargs=2, choices=range(20), required=True)
    parser.add_argument('--workers', type=int, choices=(1,2), default=1)
    parser.add_argument('--frames', type=int, default=1800)
    args = parser.parse_args()
    if not 400 <= args.frames <= 3600:
        parser.error('Bounded400..3600 frame trace required')
    run(args)
