"""Bounded card-enabled teacher observation and four-frame card input probe.

Teacher keys are audit-only and stored separately, never observation features.
No PPO or imitation update is performed by this tool.
"""
import argparse
import json
import os
from pathlib import Path
import time
import traceback

from sokurl_platform import sokurl
from sokurl_platform.bridge_shared import BridgeClient
from sokurl_platform.frame_validation import PracticeInstance, InputPair
from sokurl_platform.headless_validation import wait_for_frame_zero
from sokurl_platform.human_session import HumanMatchClient
from sokurl_platform.native_reader import PrivilegedReader, ProcessMemory
from soku_rl.env.encoding import decode_action
from soku_rl.env.observation.shared_native import sanitize_native
from soku_rl.policy.god.runtime import GodActor
from soku_rl.policy.god.shared_native import SharedNativeAPI
from soku_rl.rl.passive_opponents import PassiveOpponent
from omegaconf import OmegaConf
from types import SimpleNamespace
from soku_rl.policy.god.package import ScriptPackage
from soku_rl.policy.god.runtime import GodPolicy


def load_policy():
    root = Path(__file__).resolve().parents[2]
    source = OmegaConf.load(root/'rl/config/rules/original.yaml').god
    package = ScriptPackage(root/source.package, root/source.api_source)
    return GodPolicy('god_ai', package, '01_marisa_main.ai',
        SimpleNamespace(observation_mode='privileged_state', decision_frames=1, latency_frames=0))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--game', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--frames', type=int, default=2400)
    ap.add_argument('--passive', action='store_true')
    ap.add_argument('--card-probe-seat', type=int, choices=(0, 1))
    ap.add_argument('--round-resource-probe', action='store_true')
    args = ap.parse_args()
    if args.round_resource_probe and args.card_probe_seat is None:
        raise ValueError('Resource probe requires an explicit card probe seat')
    game, out = args.game.resolve(), args.output.resolve()
    if not 1 <= args.frames <= 7200 or out.exists() or not all(p.is_relative_to(Path('P:/SokuRL').resolve()) for p in (game, out)):
        raise ValueError('Bounded private game and fresh P output required')
    out.mkdir(parents=True)
    report = dict(status='RUNNING', frames=0, training_updates=0, cards_disabled=False,
                  teacher_keys_training=False, card_probe_seat=args.card_probe_seat,
                  passive=args.passive, events=[], card_key_frames=[0, 0])
    process = client = lifecycle = reader = None
    try:
        from bo3_native_smoke import reopen_private_game
        reopen_private_game(game,out)
        os.environ.update(SOKURL_GAME_DIR=str(game), SOKURL_TRAINING_BO3='1',
                          SOKURL_NATIVE_INPUT_COUNTERS='1', SOKURL_IDLE_WAIT='1', SOKURL_MUTE_AUDIO='1')
        for key in ('SOKURL_FAST_RESET_PROVIDER', 'SOKURL_FRESH_RESET', 'SOKURL_FIXED_WEATHER'):
            os.environ.pop(key, None)
        sokurl.GAME_DIR, sokurl.GAME_EXE = game, game/'th123.exe'
        sokurl.SKIPINTRO_INI = game/'modules/SkipIntro/SkipIntro.ini'
        policy = load_policy()
        policies = [policy, PassiveOpponent('evasive_keepaway').policy if args.passive else policy]
        actors = [GodActor(p, 2026111201+i, api_type=SharedNativeAPI) for i,p in enumerate(policies)]
        process = sokurl._launch_vs_group_from_title(1, 45, headless=True, unlimited=True,
            seed=2026111201, pause_at_start=True, capture_state=True, characters=(1,1), cards_disabled=False)[0]
        client = BridgeClient(process.pid)
        state = wait_for_frame_zero(client, process.pid)
        lifecycle = HumanMatchClient(process.pid)
        reader = PrivilegedReader(ProcessMemory(process.pid))
        engine = PracticeInstance(process, client, 0)
        previous = None
        probe = None
        resource = None
        resource_pass = False
        started = time.monotonic()
        with (out/'observations.jsonl').open('w', encoding='utf-8') as obs_file, (out/'audit-inputs.jsonl').open('w', encoding='utf-8') as audit:
            for frame in range(args.frames):
                status = lifecycle.snapshot()
                if status.phase == 'postmatch':
                    report['scores'] = status.scores
                    break
                observations = [sanitize_native(x) for x in reader.observe(state, client)]
                players = observations[0].players
                if resource is not None and status.round == resource['round']+1 and min(state.p1.hp,state.p2.hp)>0:
                    current = players[args.card_probe_seat]
                    if list(current['skills']) != resource['skills'] or list(current['cards']) != resource['cards']:
                        raise RuntimeError('Native next-round hand/skill persistence differs')
                    report['events'].append(dict(kind='native_resource_retention_pass',frame=frame,
                        before=resource,after=dict(cards=current['cards'],skills=current['skills'],
                        round=status.round,scores=status.scores)))
                    resource_pass = True
                    break
                public = dict(frame=frame, round=status.round, scores=status.scores,
                    world=observations[0].world,
                    players=[{k:v for k,v in p.items() if k not in ('keys','deck')} for p in players])
                obs_file.write(json.dumps(public)+'\n')
                keys = [tuple(decode_action(a.act_observation(o)).inputs) for a,o in zip(actors, observations)]
                # Once a real hand exists, exercise E and F with exact one-frame
                # pulses plus release on a four-frame decision grid. The original
                # engine decides legality; issued input is not accepted use.
                seat = args.card_probe_seat
                if seat is not None and frame % 4 == 0 and probe is None and state.p1.hp > 0 and state.p2.hp > 0:
                    hand = players[seat]['cards']
                    count = sum(int(hand[i]) >= 0 for i in range(0,10,2))
                    if count >= 2 and 0 < int(hand[3]) <= count:
                        probe = frame
                        report['events'].append(dict(kind='four_frame_card_probe',frame=frame,seat=seat,hand=hand))
                if seat is not None and probe is not None and frame-probe < 128:
                    elapsed = frame-probe
                    pulse = [0]*8
                    if elapsed == 0: pulse[6]=1
                    if elapsed >= 8 and elapsed % 8 == 0: pulse[7]=1
                    keys[seat]=tuple(pulse)
                if (args.round_resource_probe and resource is None and probe is not None
                        and frame >= probe+128 and any(int(x)>0 for x in players[seat]['skills'])):
                    resource=dict(frame=frame,round=status.round,cards=list(players[seat]['cards']),
                                  skills=list(players[seat]['skills']))
                    ack=client.wait_for_ack(client.forfeit_round(seat),timeout=2.)
                    if ack.result_name!='COMPLETE':raise RuntimeError('Resource-probe forfeit rejected')
                    state=client.snapshot().latest
                    report['events'].append(dict(kind='synthetic_resource_probe_forfeit',**resource))
                if resource is not None:
                    keys=[(0,)*8,(0,)*8]
                for i in (0,1): report['card_key_frames'][i] += int(bool(keys[i][6] or keys[i][7]))
                audit.write(json.dumps(dict(frame=frame,keys=keys,source='audit_only_not_lfo'))+'\n')
                marker = [(tuple(p['cards']),tuple(p['skills'])) for p in players]
                if previous is not None and marker != previous:
                    report['events'].append(dict(kind='hand_or_skill_change', frame=frame,
                        before=previous,after=marker,actions=[p['act'] for p in players],scores=status.scores))
                previous=marker
                state=engine.step(InputPair(*keys))
                consumed=[tuple(getattr(getattr(state,n).input,k) for k,_ in getattr(state,n).input._fields_) for n in ('p1','p2')]
                for i in (0,1):
                    if tuple(int(bool(v)) for v in consumed[i][6:8]) != keys[i][6:8]:
                        raise RuntimeError(f'Card input consumption mismatch frame{frame},seat{i}')
                report['frames']=frame+1
        if args.round_resource_probe and not resource_pass:
            raise RuntimeError('Resource preservation probe did not reach native next round')
        report.update(status='PASS_CARD_RESOURCE_RETENTION' if resource_pass else 'PASS_CAPTURE_AND_INPUT_TRANSPORT',seconds=time.monotonic()-started,
                      accepted_card_use='REQUIRES_HAND_CONSUMPTION_AND_ACTION_REVIEW_NOT_INPUT_COUNT')
    except BaseException:
        report.update(status='FAILED',error=traceback.format_exc())
        raise
    finally:
        if reader: reader.close()
        if lifecycle: lifecycle.close()
        if client: client.close()
        if process: sokurl.shutdown_owned(process,5)
        (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps({k:v for k,v in report.items() if k!='events'}),flush=True)


if __name__=='__main__':main()
