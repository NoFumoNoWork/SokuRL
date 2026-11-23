"""Capture an existing REP's native states and inputs without changing gameplay.

This is a single-replay diagnostic. REP poll indices are not treated as battle
frames; native frame IDs and consumed inputs come from the existing Bridge.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from event_bc import private_game
from game_runtime.startup import configure_game
from sokurl_platform.bridge_shared import calculate_state_hash
from sokurl_platform.combat_capture import CombatCaptureClient
from sokurl_platform.frame_validation import input_tuple
from sokurl_platform.memory import ProcessMemory
from sokurl_platform.native_status import remaining_replay_inputs
from sokurl_platform.replay import launch_replay
from sokurl_platform.replay_format import Replay


ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / 'rl/runs/post-reboot-startup-20261101/game'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.pending')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def player(value):
    return dict(action=int(value.actionId), sequence=int(value.sequenceId),
                subsequence=int(value.subsequenceId), animation_frame=int(value.animationFrame),
                elapsed_subsequence=int(value.elapsedInSubsequence),
                input=input_tuple(value.input), hp=int(value.hp), spirit=int(value.spirit),
                max_spirit=int(value.maxSpirit), x=float(value.x), y=float(value.y),
                hitstop=int(value.hitstop), combo=int(value.comboCount),
                combo_damage=int(value.comboDamage), card_count=int(value.cardCount),
                selected_card=int(value.selectedCardIndex), hand=list(value.handIds))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--replay', type=Path, required=True)
    ap.add_argument('--expected-sha', required=True)
    ap.add_argument('--frames', type=int, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--bridge', type=Path, required=True)
    ap.add_argument('--bridge-sha', required=True)
    args = ap.parse_args()
    source = args.replay.resolve(strict=True)
    out = args.output.resolve()
    if out.exists() or not out.is_relative_to(Path('P:/SokuRL/runs').resolve()):
        raise ValueError('new P:/SokuRL/runs output required')
    if args.frames <= 0 or digest(source) != args.expected_sha.lower():
        raise ValueError('replay identity or horizon invalid')
    if digest(args.bridge) != args.bridge_sha.lower():
        raise ValueError('Bridge SHA mismatch')
    rep = Replay.decode(source.read_bytes())
    if rep.encode() != source.read_bytes() or len(rep.matches) != 1 or rep.header[8] != 3:
        raise ValueError('expected one lossless two-seat REP')
    out.mkdir(parents=True)
    game_dir = out / 'game'
    report = dict(status='PREPARING', source=str(source), source_sha256=digest(source),
                  source_bytes=source.stat().st_size, input_words=len(rep.matches[0].input_words),
                  frame_horizon=args.frames, frame_count=0, bridge_sha256=args.bridge_sha.lower(),
                  zero_learning_updates=True,
                  replay_key_evidence='NATIVE_INPUT_SAMPLE; raw frame input is not replay key evidence')
    save(out / 'report.json', report)
    game = capture = memory = None
    old_env = {key: os.environ.get(key) for key in (
        'SOKURL_GAME_DIR', 'SOKURL_COMBAT_EVENTS', 'SOKURL_COMBAT_PROVENANCE_V10',
        'SOKURL_NATIVE_INPUT_COUNTERS', 'SOKURL_ORIGINAL_REPLAY_RECORDING',
        'SOKURL_HEADLESS_RENDER', 'SOKURL_MUTE_AUDIO', 'SOKURL_FRESH_RESET')}
    try:
        private_game(TEMPLATE, game_dir, bridge=args.bridge)
        configure_game(str(game_dir))
        os.environ.update(SOKURL_GAME_DIR=str(game_dir), SOKURL_COMBAT_EVENTS='1',
                          SOKURL_COMBAT_PROVENANCE_V10='1', SOKURL_NATIVE_INPUT_COUNTERS='1',
                          SOKURL_ORIGINAL_REPLAY_RECORDING='0', SOKURL_HEADLESS_RENDER='1',
                          SOKURL_MUTE_AUDIO='1', SOKURL_FRESH_RESET='0')
        game = launch_replay(source, 60., unlimited=True, observation_mode='diagnostic_state')
        capture = CombatCaptureClient(game.pid)
        memory = ProcessMemory(game.pid)
        raw = game.state
        if (raw.frameId != 0 or (int(raw.p1.characterId), int(raw.p2.characterId))
                != tuple(p.character for p in rep.matches[0].players)):
            raise RuntimeError('native frame zero does not match REP identity')
        if raw.stateHash != calculate_state_hash(raw):
            raise RuntimeError('native replay frame-zero hash mismatch')
        report.update(status='RUNNING', native_pid=game.pid, combat_abi=capture.version)
        save(out / 'report.json', report)
        last = 0
        event_counts = {}
        with gzip.open(out / 'frames.jsonl.gz', 'wt', encoding='utf-8') as frames, gzip.open(
                out / 'events.jsonl.gz', 'wt', encoding='utf-8') as events:
            frames.write(json.dumps(dict(frame=0, segment=int(raw.segmentId),
                                         players=[player(raw.p1), player(raw.p2)])) + '\n')
            while last < args.frames:
                count = min(32, args.frames - last)
                seq = game.client.step(count)
                ack = game.client.wait_for_ack(seq, timeout=20.)
                if ack.ack_seq != seq or ack.result_name not in {'ACCEPTED', 'COMPLETE'}:
                    raise RuntimeError(f'native replay step failed at {last}: {ack.result_name}')
                deadline = time.monotonic() + 20.
                while True:
                    state = game.client.snapshot()
                    if state.game_frame == last + count and state.run_state_name == 'PAUSED':
                        break
                    if state.game_frame > last + count or time.monotonic() > deadline:
                        raise RuntimeError(f'native replay step incomplete at {last}: '
                                           f'frame={state.game_frame} state={state.run_state_name}')
                    time.sleep(0.005)
                batch = game.client.drain_frames()
                if len(batch) != count:
                    raise RuntimeError(f'native frame ring returned {len(batch)} instead of {count}')
                for state in batch:
                    expected = last + 1
                    if state.frameId != expected or state.stateHash != calculate_state_hash(state):
                        raise RuntimeError(f'native replay frame/hash mismatch at {expected}')
                    frames.write(json.dumps(dict(frame=expected, segment=int(state.segmentId),
                                                 players=[player(state.p1), player(state.p2)])) + '\n')
                    last = expected
                for event in capture.drain():
                    event_counts[event['kind']] = event_counts.get(event['kind'], 0) + 1
                    events.write(json.dumps(event, default=list) + '\n')
                if game.client.snapshot().dropped_frames:
                    raise RuntimeError('native replay dropped frames')
                if last % 1024 < count or last == args.frames:
                    memory.begin_frame()
                    remaining = remaining_replay_inputs(memory)
                    report.update(frame_count=last, remaining_replay_inputs=remaining,
                                  event_counts=event_counts)
                    save(out / 'report.json', report)
                    print(f'replay {last}/{args.frames} remaining_words={remaining}', flush=True)
        report.update(status='COMPLETE', frame_count=last,
                      frame_sha256=digest(out / 'frames.jsonl.gz'),
                      event_sha256=digest(out / 'events.jsonl.gz'),
                      event_counts=event_counts)
    except BaseException:
        report.update(status='FAILED', error=traceback.format_exc())
        raise
    finally:
        for resource in (memory, capture, game):
            if resource is not None:
                resource.close()
        report['native_closed'] = game is None or not game.process.is_running()
        if (game_dir / 'private-runtime-owner.json').exists():
            finish = subprocess.run([sys.executable, '-B', str(ROOT / 'rl/tools/runtime_storage.py'),
                                     'finish', str(game_dir / 'private-runtime-owner.json')],
                                    capture_output=True, text=True, timeout=60.)
            report['cleanup_finish_code'] = finish.returncode
            receipt_path = game_dir / 'private-archive-cleanup.json'
            report['cleanup_receipt'] = receipt_path.exists()
            if receipt_path.exists():
                receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
                report['cleanup_status'] = receipt.get('status')
                report['archives_recovered'] = len(receipt.get('removed', [])) == 6
                report['source_game_unmodified'] = receipt.get('source_game_modified') is False
            if finish.returncode:
                report['cleanup_error'] = finish.stderr or finish.stdout
        report['source_unchanged'] = digest(source) == args.expected_sha.lower()
        report['bridge_unchanged'] = digest(game_dir / 'modules/SokuRLBridge/SokuRLBridge.dll') == args.bridge_sha.lower() if game_dir.exists() else False
        if report['status'] == 'COMPLETE' and (report.get('cleanup_finish_code') != 0 or not all(report.get(key) for key in (
                'native_closed', 'cleanup_receipt', 'archives_recovered',
                'source_game_unmodified', 'source_unchanged', 'bridge_unchanged'))):
            report.update(status='FAILED', error='final native resource or identity check failed')
        save(out / 'report.json', report)
    if report['status'] != 'COMPLETE':
        raise RuntimeError(report.get('error', 'native replay inspection failed'))


if __name__ == '__main__':
    main()
