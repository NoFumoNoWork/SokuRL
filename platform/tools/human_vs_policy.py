"""Platform entry: one private local game and an explicit external policy worker."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'platform/src'))
from sokurl_platform.human_match import (PolicyWorker, KeyboardControls, play_frames,
    ModelCharacterMismatch, show_character_warning, play_matches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    policy_source = parser.add_mutually_exclusive_group(required=True)
    policy_source.add_argument('--checkpoint', type=Path)
    policy_source.add_argument('--rule-policy-worker', type=Path,
                               help='Checkpoint-free policy worker for a prepared MATCH game')
    parser.add_argument('--environment', type=Path)
    parser.add_argument('--template', type=Path, default=ROOT/'rl/runs/post-reboot-startup-20261101/game')
    parser.add_argument('--bridge', type=Path, default=None)
    parser.add_argument('--prepared-game', type=Path,
                        help='Isolated MATCH patch game next to a fresh session output directory')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--policy-worker', type=Path, default=ROOT/'rl/tools/human_policy_worker.py')
    parser.add_argument('--human-character', type=int, choices=range(20), default=1)
    parser.add_argument('--ai-seat', type=int, choices=(0,1), default=0)
    parser.add_argument('--seed', type=int, default=20261109)
    parser.add_argument('--direct-battle',action='store_true',help='Legacy bounded transport/reset testing only')
    parser.add_argument('--cards-disabled',action=argparse.BooleanOptionalAction,default=False)
    parser.add_argument('--sample', action='store_true', help='Sample policy actions; default is argmax')
    parser.add_argument('--max-frames', type=int, default=0, help='Zero waits for player exit')
    parser.add_argument('--smoke-inputs', action='store_true', help='Explicit bounded automated transport test')
    parser.add_argument('--smoke-round-frames', type=int, default=0)
    parser.add_argument('--headless', action='store_true', help='Bounded automated smoke only')
    args = parser.parse_args()
    if args.prepared_game and (args.direct_battle or args.output is None or args.bridge is None):
        parser.error('--prepared-game requires --output and --bridge in native MATCH mode')
    if args.rule_policy_worker:
        if not args.prepared_game or args.environment or args.sample:
            parser.error('--rule-policy-worker requires a prepared MATCH game without --environment or --sample')
        args.rule_policy_worker = args.rule_policy_worker.resolve(strict=True)
    else:
        args.checkpoint = args.checkpoint.resolve(strict=True)
    if args.bridge is None:
        args.bridge=(ROOT/'platform/build/bridge/Release/SokuRLBridge.dll' if args.direct_battle
                     else Path('P:/SokuRL/runtime-assets/human-match-bridge/SokuRLBridge.dll'))
    args.bridge=args.bridge.resolve(strict=True)
    environment = None
    if args.checkpoint:
        environment = (args.environment or args.checkpoint.parent/'environment.yaml').resolve(strict=True)
    if (args.headless or args.smoke_inputs or args.smoke_round_frames) and not args.direct_battle:
        parser.error('Legacy headless/input/reset smoke requires explicit --direct-battle')
    if (args.headless or args.smoke_inputs or args.smoke_round_frames) and not 0 < args.max_frames <= 1200:
        parser.error('automated smoke requires an explicit 1..1200 frame bound')
    out = args.output or Path('P:/SokuRL/runs')/('human-match-'+datetime.now().strftime('%Y%m%d-%H%M%S'))
    out = out.resolve()
    game_dir = args.prepared_game.resolve(strict=True) if args.prepared_game else out/'game'
    if args.prepared_game:
        deployed = game_dir/'modules/SokuRLBridge/SokuRLBridge.dll'
        if (out.parent != game_dir.parent or out == game_dir or
                deployed.read_bytes() != args.bridge.read_bytes()):
            parser.error('Prepared MATCH game and matching patch must be in the same session')
    if out.exists() or (not args.prepared_game and not out.is_relative_to(Path('P:/SokuRL').resolve())):
        parser.error('A fresh session output directory is required')
    out.mkdir(parents=True)
    report = dict(status='PREPARING', checkpoint=str(args.checkpoint) if args.checkpoint else None,
                  environment=str(environment) if environment else None,
                  seed=args.seed, ai_seat=args.ai_seat, output=str(out), training=False)
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Preparing the frozen policy and private game. Logs: '+str(out),flush=True)
    game = worker = bridge = lifecycle = None
    try:
        if args.prepared_game:
            for key in tuple(os.environ):
                if key.startswith('SOKURL_'):
                    del os.environ[key]
        os.environ.update(SOKURL_ANIMATION_PLAYERS_ONLY='1', SOKURL_COMPACT_OBSERVATION='0',
                          SOKURL_COMBAT_EVENTS='1', SOKURL_NATIVE_INPUT_COUNTERS='1',
                          SOKURL_COMBAT_PROVENANCE_V10='1', SOKURL_WEATHER_HP_AUDIT='1',
                          SOKURL_IDLE_WAIT='1', SOKURL_MUTE_AUDIO='1' if args.headless else '0')
        for key in ('SOKURL_FAST_RESET_PROVIDER','SOKURL_FRESH_RESET','SOKURL_FIXED_WEATHER'):
            os.environ.pop(key, None)
        with (out/'policy.stderr.log').open('w', encoding='utf-8') as error_log:
            command = [sys.executable,'-B','-X','utf8',str(args.rule_policy_worker or args.policy_worker)]
            if args.rule_policy_worker:
                command += ['--seed', str(args.seed)]
            else:
                command += ['--checkpoint', str(args.checkpoint), '--environment', str(environment),
                            '--output', str(out)]
            if args.sample: command.append('--sample')
            worker = PolicyWorker(command,error_log,timeout=600.)
            if args.prepared_game:
                ready = worker.request('describe', bridge=str(args.bridge))
            else:
                ready = worker.request('prepare', template=str(args.template.resolve()),
                                       game=str(game_dir), bridge=str(args.bridge))
            report.update(ready)
            if args.rule_policy_worker:
                print(f'Rule policy ready: {ready["policy"]} ({ready["script"]}).', flush=True)
            worker.timeout = 15.
            os.environ['SOKURL_GAME_DIR'] = str(game_dir)
            from sokurl_platform import sokurl
            from sokurl_platform.bridge_shared import BridgeClient
            characters = (1,args.human_character) if args.ai_seat == 0 else (args.human_character,1)
            if args.prepared_game:
                from sokurl_platform.human_session import HumanMatchClient
                import psutil

                launch_env = dict(os.environ, SOKURL_HUMAN_MATCH='1', SOKURL_VS_BOOTSTRAP='0',
                                  SOKURL_CAPTURE_IMAGES='2', SOKURL_CARDS_DISABLED=str(int(args.cards_disabled)))
                game = psutil.Popen([str(game_dir/'th123.exe')], cwd=game_dir, env=launch_env)
                deadline = time.monotonic()+45
                while lifecycle is None:
                    if game.poll() is not None:
                        raise RuntimeError(f'TH123 exited during startup ({game.returncode})')
                    sokurl.raise_if_startup_error(game.pid)
                    try:
                        lifecycle = HumanMatchClient(game.pid)
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError('TH123 started without the MATCH patch mapping') from None
                        time.sleep(.1)
            else:
                game = sokurl._launch_vs_group_from_title(1,45,headless=args.headless,unlimited=args.headless,
                    seed=args.seed,pause_at_start=True,capture_images=args.direct_battle and not args.headless,
                    capture_state=not args.direct_battle or args.headless,characters=characters,cards_disabled=args.cards_disabled,
                    human_match=not args.direct_battle,human_ai_seat=args.ai_seat)[0]
            bridge = BridgeClient(game.pid)
            if args.direct_battle:
                deadline = time.monotonic()+30
                while not (bridge.snapshot().in_gameplay and bridge.snapshot().run_state_name=='PAUSED'):
                    sokurl.raise_if_startup_error(game.pid)
                    if time.monotonic()>deadline: raise TimeoutError('paused frame zero not ready')
                    time.sleep(.01)
            elif lifecycle is None:
                from sokurl_platform.human_session import HumanMatchClient
                lifecycle=HumanMatchClient(game.pid)
            class SmokeControls:
                def read(self,frame):
                    phase=frame%48
                    return dict(keys=(int(phase<12)-int(24<=phase<32),0,int(12<=phase<16),
                                      int(16<=phase<20),int(20<=phase<24),int(24<=phase<32),0,0),
                                focused=True,stop=False,reset=False,pause=False)
            controls = SmokeControls() if args.smoke_inputs else KeyboardControls(game.pid,native_session=not args.direct_battle)
            report.update(status='PLAYING' if args.direct_battle else 'WAITING_SELECTION',game_pid=game.pid,worker_pid=worker.process.pid,characters=None if args.prepared_game else characters,
                          cards_disabled=args.cards_disabled,native_session=not args.direct_battle)
            (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
            if args.prepared_game:
                print('At the original title choose VS PLAYER. Select Marisa for the model seat.', flush=True)
            print('AI controls '+('P1' if args.ai_seat==0 else 'P2')+'. Player: arrows, Z/X/C, A=D, S/D=cards ('+('disabled' if args.cards_disabled else 'enabled')+').',flush=True)
            print(('Legacy direct test: F5 reset; F6 pause; Esc exit.' if args.direct_battle else
                   'Select characters, stage and music in the game. Full native matches; F6 pause; F10 closes this session. Postmatch stays open for native dialog/replay/next match.')+' Logs: '+str(out),flush=True)
            with (out/'decisions.jsonl').open('w',encoding='utf-8') as events:
                def record(event):
                    events.write(json.dumps(event)+'\n')
                    if event['kind'] in ('takeover_started','takeover_released','character_rejected'):
                        report.update(status={'takeover_started':'PLAYING','takeover_released':'WAITING_NEXT_MATCH','character_rejected':'WAITING_CORRECT_CHARACTER'}[event['kind']],last_transition=event)
                        if event['kind'] == 'takeover_started':
                            report['characters'] = event['characters']
                        (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
                        print(f'{report["status"]}: {event}', flush=True)
                if args.direct_battle:
                    report['session'] = play_frames(bridge,worker,controls,seed=args.seed,ai_seat=args.ai_seat,
                        max_frames=args.max_frames,smoke_round_frames=args.smoke_round_frames,record=record,alive=game.is_running)
                else:
                    report['session'] = play_matches(bridge,lifecycle,worker,controls,ai_seat=args.ai_seat,
                        max_frames=args.max_frames,record=record,alive=game.is_running)
            report['status']='PASS'
    except ModelCharacterMismatch as error:
        report.update(status='CHARACTER_MISMATCH',error=str(error),actual_model_character=error.actual)
        show_character_warning(error)
        raise SystemExit(2)
    except KeyboardInterrupt:
        report['status']='USER_STOPPED'
    except BaseException:
        report.update(status='FAILED',error=traceback.format_exc())
        raise
    finally:
        failures=[]
        if lifecycle:lifecycle.close()
        if bridge:
            try: bridge.release()
            except Exception as error: failures.append(repr(error))
            bridge.close()
        if game:
            try:
                from sokurl_platform import sokurl
                sokurl.shutdown_owned(game,5)
            except Exception as error: failures.append(repr(error))
        if worker:
            try: worker.close()
            except Exception as error: failures.append(repr(error))
        deployed=game_dir/'modules/SokuRLBridge/SokuRLBridge.dll'
        report['private_dll_unchanged'] = deployed.exists() and hashlib.sha256(deployed.read_bytes()).hexdigest()==report.get('bridge_sha256')
        report['cleanup_errors']=failures
        if failures: report['status']='FAILED_CLEANUP'
        (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__': main()
