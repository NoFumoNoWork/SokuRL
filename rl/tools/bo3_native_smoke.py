"""Bounded opt-in native BO3 lifecycle acceptance; never starts PPO."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
from dataclasses import asdict

from event_bc import private_game
from sokurl_platform import sokurl
from sokurl_platform.bridge_shared import BridgeClient
from sokurl_platform.frame_validation import PracticeInstance, InputPair, copy_state, NEUTRAL
from sokurl_platform.headless_validation import wait_for_frame_zero
from sokurl_platform.human_session import HumanMatchClient

ROOT = Path(__file__).resolve().parents[2]


def reopen_private_game(game, evidence):
    """Restore only hash-identified immutable archives of a finished private run."""
    from runtime_storage import (STORAGE_ROOT, owner_alive, file_hash, register_cleanup,
                                 bind_private_th105, archive_cache_path, checked_game_root, private_game_running)
    game = checked_game_root(game)
    if game.is_relative_to((STORAGE_ROOT/'runtime-templates').resolve()):
        raise ValueError('Cannot reopen the reusable template as a disposable game')
    marker = game/'private-runtime-owner.json'
    old_marker = marker.read_bytes()
    spec = json.loads(old_marker)
    if owner_alive(spec['owner']):
        raise RuntimeError('Prior private game owner is still alive')
    if private_game_running(game):
        raise RuntimeError('Private game is already running or cannot be identified')
    if Path(spec['game']).resolve()!=game or spec['bridge_sha256']!=file_hash(game/'modules/SokuRLBridge/SokuRLBridge.dll'):
        raise RuntimeError('Private identity changed')
    receipt = game/'private-archive-cleanup.json'
    old_receipt = None
    if receipt.exists():
        old_receipt = receipt.read_bytes()
        prior_receipt = json.loads(old_receipt)
        if (prior_receipt.get('status') != 'REMOVED_PRIVATE_ARCHIVES'
                or prior_receipt.get('source_game_modified') is not False):
            raise RuntimeError('Prior private cleanup receipt is invalid')
        previous = evidence/f'previous-private-archive-cleanup-{hashlib.sha256(old_receipt).hexdigest()[:12]}.json'
        if previous.exists() and previous.read_bytes() != old_receipt:
            raise RuntimeError('Prior private cleanup evidence differs')
        previous.write_bytes(old_receipt)
    (evidence/'previous-runtime-owner.json').write_bytes(old_marker)
    linked = []
    try:
        for name, digest in spec['archives'].items():
            cache = archive_cache_path(name, digest)
            target = game / name
            if not target.resolve().is_relative_to(game):
                raise ValueError('Archive escaped private game')
            if not target.exists():
                os.link(cache, target)
                linked.append((target, cache))
        bind_private_th105(game)
        register_cleanup(game, expected_archives=spec['archives'], previous_marker=old_marker, previous_receipt=old_receipt)
    except BaseException:
        for target, cache in linked:
            if target.exists() and cache.exists() and target.samefile(cache):
                target.unlink()
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--bridge', type=Path, required=True)
    ap.add_argument('--seat', type=int, choices=(0, 1), required=True)
    ap.add_argument('--prepared-game', type=Path)
    ap.add_argument('--render', action='store_true')
    ap.add_argument('--accounting', action='store_true', help='Two real timeout losses through the RL adapter')
    ap.add_argument('--student-hp', type=int, default=10000)
    ap.add_argument('--opponent-hp', type=int, default=10000)
    ap.add_argument('--default-off', action='store_true')
    ap.add_argument('--verify-reset', action='store_true', help='Fresh reset completed BO3 in the same PID')
    args = ap.parse_args()
    from runtime_storage import STORAGE_ROOT
    if not all(1 <= x <= 10000 for x in (args.student_hp, args.opponent_hp)):
        raise ValueError('Positive test HP required')
    out = args.output.resolve()
    if out.exists() or not out.is_relative_to(STORAGE_ROOT.resolve()):
        raise ValueError('Fresh output under the configured storage root required')
    out.mkdir(parents=True)
    (out/'smoke-source.py').write_bytes(Path(__file__).read_bytes())
    report = dict(status='PREPARING', training_updates=0, seat=args.seat,
                  synthetic_short_rounds=True, real_damage_from_forfeits=0, events=[])
    process = client = lifecycle = None
    try:
        game = args.prepared_game.resolve() if args.prepared_game else out/'game'
        if args.prepared_game:
            if not game.is_relative_to(STORAGE_ROOT.resolve()) or (game/'modules/SokuRLBridge/SokuRLBridge.dll').read_bytes()!=args.bridge.read_bytes():
                raise ValueError('Prepared private game DLL differs')
            reopen_private_game(game,out)
        else:
            template = Path(os.environ.get(
                'SOKURL_GAME_TEMPLATE', ROOT/'rl/runs/post-reboot-startup-20261101/game'))
            private_game(template, game, bridge=args.bridge)
        os.environ.update(SOKURL_GAME_DIR=str(game), SOKURL_TRAINING_BO3='0' if args.default_off else '1',
                          SOKURL_NATIVE_INPUT_COUNTERS='1', SOKURL_IDLE_WAIT='1',
                          SOKURL_MUTE_AUDIO='1', SOKURL_COMBAT_EVENTS='1')
        for key in ('SOKURL_FAST_RESET_PROVIDER', 'SOKURL_FRESH_RESET', 'SOKURL_FIXED_WEATHER'):
            os.environ.pop(key, None)
        if args.verify_reset:
            if args.default_off: raise ValueError('BO3 completed reset probe requires enabled mode')
            os.environ['SOKURL_FRESH_RESET']='1'
        # Platform launcher resolves these constants at import, before CLI setup.
        sokurl.GAME_DIR = game
        sokurl.GAME_EXE = game/'th123.exe'
        sokurl.SKIPINTRO_INI = game/'modules/SkipIntro/SkipIntro.ini'
        process = sokurl._launch_vs_group_from_title(1, 45, headless=True, unlimited=True,
            seed=2026111109, pause_at_start=True, capture_state=True, capture_images=args.render,
            characters=(1, 1), cards_disabled=False)[0]
        client = BridgeClient(process.pid)
        state = wait_for_frame_zero(client, process.pid)
        if args.default_off:
            engine = PracticeInstance(process, client, 0)
            for _ in range(32):state=engine.step(InputPair(NEUTRAL,NEUTRAL))
            before=(state.p1.hp,state.p2.hp)
            result=client.wait_for_ack(client.forfeit_round(args.seat),timeout=2.)
            after=client.snapshot().latest
            if result.result_name!='INVALID_COMMAND' or (after.p1.hp,after.p2.hp)!=before:
                raise RuntimeError('Default-off Bridge accepted forfeit or changed HP')
            report.update(status='PASS_DEFAULT_OFF',frames=32,rejected_command=result.result_name)
            return
        lifecycle = HumanMatchClient(process.pid)
        engine = PracticeInstance(process, client, 0)
        initial = copy_state(state)
        (initial.p1 if args.seat == 0 else initial.p2).hp = args.student_hp
        (initial.p2 if args.seat == 0 else initial.p1).hp = args.opponent_hp
        state = engine.apply_simple(initial)
        adapter = None
        if args.accounting:
            from soku_rl.rl.bo3_contract import BO3Config
            from soku_rl.rl.bo3_native_adapter import NativeBO3Adapter
            adapter = NativeBO3Adapter(args.seat, BO3Config(round_limit_frames=320))
            report['accounting'] = []
        report.update(status='RUNNING', pid=process.pid)
        # Controlled round losses: student, opponent, student. All are synthetic
        # forfeits (not combat KOs), and original scores must confirm each one.
        pending = False
        interventions = 0
        previous_score = (0, 0)
        ready_since = 0
        score_at_forfeit = (0, 0)
        round_at_forfeit = 0
        started = time.monotonic()
        for _ in range(5000):
            status = lifecycle.snapshot()
            accounted = adapter.observe(status,state) if adapter else None
            if accounted and (accounted.events or accounted.damage_dealt or accounted.damage_taken):
                report['accounting'].append(dict(frame=int(state.frameId),**asdict(accounted)))
            if int(state.frameId) % 300 == 0:
                report['events'].append(dict(kind='lifecycle_sample',frame=int(state.frameId),
                    round=status.round,score=status.scores,hp=[state.p1.hp,state.p2.hp],
                    actions=[state.p1.actionId,state.p2.actionId]))
            if status.scores != previous_score:
                report['events'].append(dict(kind='native_score', frame=int(state.frameId),
                    score=status.scores, round=status.round, hp=[state.p1.hp, state.p2.hp]))
                previous_score = status.scores
            if status.phase == 'postmatch':
                expected = ((2,0) if args.seat == 1 else (0,2)) if adapter else ((2,1) if args.seat == 1 else (1,2))
                if status.scores != expected or interventions != (2 if adapter else 3):
                    raise RuntimeError(f'Unexpected match result {status.scores}')
                report.update(status='PASS_NATIVE_BO3', scores=status.scores,
                              frames=int(state.frameId), seconds=time.monotonic()-started)
                if adapter and (not accounted.terminated or any(x['damage_dealt'] or x['damage_taken'] for x in report['accounting'])):
                    raise RuntimeError('Timeout accounting fabricated damage or failed match termination')
                break
            if pending and status.scores != score_at_forfeit and status.round != round_at_forfeit and state.p1.hp > 0 and state.p2.hp > 0:
                pending = False
                ready_since = int(state.frameId)
                report['events'].append(dict(kind='next_round', frame=ready_since,
                    round=status.round, score=status.scores,
                    gauge=[state.p1.cardGauge, state.p2.cardGauge],
                    count=[state.p1.cardCount, state.p2.cardCount]))
            due = accounted.request_forfeit if adapter else not pending and int(state.frameId)-ready_since >= 320
            if due:
                loser = args.seat if adapter or interventions != 1 else 1-args.seat
                if interventions >= 3:
                    raise RuntimeError('Too many short-test interventions')
                if args.student_hp != 10000 or args.opponent_hp != 10000:
                    fixture = copy_state(state)
                    (fixture.p1 if args.seat == 0 else fixture.p2).hp = args.student_hp
                    (fixture.p2 if args.seat == 0 else fixture.p1).hp = args.opponent_hp
                    state = engine.apply_simple(fixture)
                    report['events'].append(dict(kind='pre_forfeit_hp_fixture',frame=int(state.frameId),
                        hp=[state.p1.hp,state.p2.hp],synthetic=True))
                player = state.p1 if loser == 0 else state.p2
                report['events'].append(dict(kind='timeout_forfeit' if adapter or interventions != 1 else 'opponent_test_forfeit',
                    loser=loser, frame=int(state.frameId), hp_before=player.hp,
                    both_hp_before=[state.p1.hp,state.p2.hp],
                    synthetic=True, damage_reward=0))
                score_at_forfeit, round_at_forfeit = status.scores, status.round
                seq = client.forfeit_round(loser)
                result = client.wait_for_ack(seq, timeout=2.)
                if result.result_name != 'COMPLETE':
                    raise RuntimeError(f'Forfeit command rejected: {result.result_name}')
                state = client.snapshot().latest
                if (state.p1 if loser == 0 else state.p2).hp != 0:
                    raise RuntimeError('Native forfeit did not clear losing HP')
                if adapter:
                    step = adapter.observe(lifecycle.snapshot(),state,synthetic_hp_zero=True)
                    report['accounting'].append(dict(frame=int(state.frameId),**asdict(step)))
                interventions += 1
                pending = True
            state = engine.step(InputPair(NEUTRAL, NEUTRAL))
        else:
            raise RuntimeError('Native BO3 failed to complete within5000frames')
        if args.verify_reset:
            before_segment=int(state.segmentId)
            reset_seed=2026111207
            started=time.perf_counter()
            sequence=client.reset_episode(reset_seed)
            state=client.wait_for_reset(sequence,before_segment+1,reset_seed,10.)
            reset_seconds=time.perf_counter()-started
            status=lifecycle.snapshot()
            if (status.phase!='battle' or status.scores!=(0,0) or status.round!=0
                    or min(state.p1.hp,state.p2.hp)<=0):
                raise RuntimeError('Completed BO3 fresh reset did not restore a living score0:0 match')
            # Rebuild only Python validation cursors; original game/PID remains.
            engine=PracticeInstance(process,client,0)
            for _ in range(32):state=engine.step(InputPair(NEUTRAL,NEUTRAL))
            report['completed_match_reset']=dict(pid=process.pid,same_pid=True,seconds=reset_seconds,
                segment_before=before_segment,segment_after=int(state.segmentId),
                scores=status.scores,round=status.round,following_frames=int(state.frameId))
    except BaseException:
        report.update(status='FAILED', error=traceback.format_exc())
        raise
    finally:
        if lifecycle: lifecycle.close()
        if client: client.close()
        if process: sokurl.shutdown_owned(process, 5)
        deployed = game/'modules/SokuRLBridge/SokuRLBridge.dll'
        report['private_dll_unchanged'] = deployed.exists() and deployed.read_bytes() == args.bridge.read_bytes()
        report['bridge_sha256'] = hashlib.sha256(args.bridge.read_bytes()).hexdigest()
        (out/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
